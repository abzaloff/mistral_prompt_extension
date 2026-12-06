"""Private ComfyUI text-generation worker for Mistral++ CLIP file choices.

This process uses the private pinned Comfy backend and Forge's Python.
It does not import or depend on the forge-ai-prompt example extension.
"""

import json
import os
import sys
import traceback
from pathlib import Path


_clip = None
_clip_key = None


def _initialize():
    core = Path(os.environ["MISTRAL_COMFY_CORE"]).resolve()
    if not (core / "comfy" / "sd.py").is_file():
        raise RuntimeError(f"ComfyUI core was not found: {core}")
    os.chdir(core)
    sys.path.insert(0, str(core))
    sys.argv[:] = [sys.argv[0]]

    import torch
    from comfy.cli_args import args, enables_dynamic_vram

    control = None
    if enables_dynamic_vram():
        try:
            import comfy_aimdo.control as control

            reserve = getattr(args, "reserve_vram", None)
            control.init(simple_vram_headroom=None if reserve is None else int(reserve * 1024**3))
        except Exception as exc:
            print(f"Mistral++: dynamic VRAM initialization skipped: {exc}", flush=True)
            control = None

    import comfy.model_management as memory
    import comfy.model_patcher as patcher
    import comfy.memory_management as memory_state

    if control is not None and memory.is_nvidia() and memory.torch_version_numeric >= (2, 8):
        try:
            devices = [d.index for d in memory.get_all_torch_devices() if d.type == "cuda"]
            headroom = int(getattr(args, "vram_headroom", 0) * 1024**3)
            if devices and control.init_devices((index, headroom) for index in devices):
                patcher.CoreModelPatcher = patcher.ModelPatcherDynamic
                memory_state.aimdo_enabled = True
                print("Mistral++: Comfy dynamic VRAM enabled", flush=True)
        except Exception as exc:
            print(f"Mistral++: dynamic VRAM unavailable: {exc}", flush=True)

    import comfy.sd as sd
    import folder_paths

    return torch, memory, sd, folder_paths


def _generate(request, engine):
    global _clip, _clip_key

    torch, memory, sd, folder_paths = engine
    path = Path(request["encoder_path"]).resolve()
    root = Path(request["encoder_root"]).resolve()
    if not path.is_file() or root not in path.parents or path.suffix.lower() != ".safetensors":
        raise ValueError("Selected encoder is missing or outside its text encoder folder.")
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if _clip is None or _clip_key != key:
        _clip = None
        _clip_key = None
        _clip = sd.load_clip(
            ckpt_paths=[str(path)],
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=sd.CLIPType.MOSS_IMAGE,
        )
        _clip_key = key
        print(f"Mistral++: loaded Comfy text encoder {path.name}", flush=True)

    from PIL import Image, ImageOps
    import numpy as np

    images = []
    for image_path in request.get("image_paths", []):
        with Image.open(image_path) as source:
            picture = ImageOps.exif_transpose(source).convert("RGB")
        picture.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        pixels = np.asarray(picture).astype("float32") / 255.0
        images.append(torch.from_numpy(pixels)[None, ...])

    tokens = _clip.tokenize(
        request["prompt"], images=images, thinking=False, skip_template=False,
    )
    import comfy.utils

    progress_path = Path(request["progress_path"])
    previous_hook = comfy.utils.PROGRESS_BAR_HOOK

    def report_progress(current, total, _preview=None, **_kwargs):
        try:
            progress_path.write_text(f"{current}/{total}", encoding="ascii")
        except OSError:
            pass

    comfy.utils.set_progress_bar_global_hook(report_progress)
    try:
        with torch.inference_mode():
            generated = _clip.generate(
                tokens,
                do_sample=float(request["temperature"]) > 0,
                max_length=int(request["maximum_tokens"]),
                temperature=max(float(request["temperature"]), 0.01),
                top_k=64,
                top_p=float(request["top_p"]),
                min_p=0.05,
                repetition_penalty=1.05,
                seed=0,
                mtp=False,
            )
            decoded = _clip.decode(generated)
            report_progress(len(generated), int(request["maximum_tokens"]))
    finally:
        comfy.utils.set_progress_bar_global_hook(previous_hook)
    result = decoded.rpartition("</think>")[-1].strip()
    if not result:
        raise ValueError("The selected encoder returned no final answer.")
    return result


def main():
    engine = _initialize()
    _, memory, _, _ = engine
    for raw in sys.stdin.buffer:
        request = None
        try:
            request = json.loads(raw.decode("utf-8"))
            answer = {"ok": True, "text": _generate(request, engine)}
        except Exception as exc:
            traceback.print_exc()
            answer = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            try:
                memory.unload_all_models()
                memory.soft_empty_cache()
            except Exception:
                traceback.print_exc()
        if request and request.get("result_path"):
            target = Path(request["result_path"])
            pending = target.with_suffix(".tmp")
            pending.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
            os.replace(pending, target)
        else:
            print(json.dumps(answer, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
