"""Run selected CLIP files through Mistral++'s private ComfyUI worker."""

import atexit
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from threading import RLock

from mistral_runtime import CORE, ready


_lock = RLock()
_worker = None
_worker_key = None


def encoder_path(name):
    """Resolve only files offered by Forge's text encoder directories."""
    from modules import paths, shared
    from modules_forge import main_entry

    if not main_entry.module_list:
        main_entry.refresh_models()
    path = main_entry.module_list.get(name)
    roots = [os.path.abspath(os.path.join(paths.models_path, "text_encoder")),
             *map(os.path.abspath, shared.cmd_opts.text_encoder_dirs or [])]
    if path is None or not any(_is_under(os.path.abspath(path), root) for root in roots):
        raise ValueError(f"Forge text encoder is unavailable: {name}")
    return Path(path).resolve()


def _is_under(path, root):
    try:
        return os.path.normcase(os.path.commonpath((path, root))) == os.path.normcase(root)
    except ValueError:
        return False


def _stop_worker():
    global _worker, _worker_key

    process, _worker, _worker_key = _worker, None, None
    if process is None:
        return
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
    if process.stdin:
        process.stdin.close()


atexit.register(_stop_worker)


def _start_worker():
    global _worker, _worker_key

    core = CORE
    python = Path(sys.executable)
    key = (str(core), str(python))
    if _worker is not None and _worker.poll() is None and _worker_key == key:
        return _worker
    _stop_worker()
    if not ready():
        raise ValueError("Private text backend is not installed. Restart Forge without --skip-install.")
    environment = os.environ.copy()
    environment["MISTRAL_COMFY_CORE"] = str(core)
    environment["PYTHONPATH"] = str(core) + os.pathsep + environment.get("PYTHONPATH", "")
    environment["PYTHONNOUSERSITE"] = "1"
    environment["TQDM_DISABLE"] = "1"
    _worker = subprocess.Popen(
        [str(python), "-u", str(Path(__file__).with_name("mistral_comfy_worker.py"))],
        stdin=subprocess.PIPE, cwd=str(core), env=environment,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    _worker_key = key
    return _worker


def generate_selected(name, prompt, images, temperature, maximum_tokens, top_p,
                      auto_unload=False):
    """Generate text independently of Forge's current image/text encoder."""
    if not prompt or not prompt.strip():
        raise ValueError("Prompt is empty.")
    if not 0 < int(maximum_tokens) <= 32768:
        raise ValueError("Max tokens must be between 1 and 32768.")
    path = encoder_path(name)

    with _lock, tempfile.TemporaryDirectory(prefix="mistral_clip_") as temporary:
        progress_started = False
        try:
            process = _start_worker()
            image_paths = []
            for index, image in enumerate(images or []):
                image_path = Path(temporary) / f"image_{index}.png"
                image.save(image_path)
                image_paths.append(str(image_path))
            result_path = Path(temporary) / "result.json"
            progress_path = Path(temporary) / "progress.txt"
            request = {
                "encoder_path": str(path), "encoder_root": str(path.parent),
                "prompt": prompt.strip(), "image_paths": image_paths,
                "temperature": float(temperature), "maximum_tokens": int(maximum_tokens),
                "top_p": float(top_p), "result_path": str(result_path),
                "progress_path": str(progress_path),
            }
            process.stdin.write((json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8"))
            process.stdin.flush()
            deadline = time.monotonic() + 600
            progress = None
            print(f"Mistral++: loading {name} and preparing generation...", flush=True)
            while not result_path.is_file():
                if progress_path.is_file():
                    try:
                        current = progress_path.read_text(encoding="ascii").strip()
                    except OSError:
                        current = ""
                    if current and current != progress and "/" in current:
                        progress = current
                        print(f"\rMistral++ selected encoder: {current} tokens", end="", flush=True)
                        progress_started = True
                if process.poll() is not None:
                    raise RuntimeError(f"Comfy text worker exited with code {process.returncode}; see the Forge console.")
                if time.monotonic() > deadline:
                    raise TimeoutError("Comfy text generation exceeded 10 minutes.")
                time.sleep(0.05)
            if progress_path.is_file():
                current = progress_path.read_text(encoding="ascii").strip()
                if current and current != progress and "/" in current:
                    print(f"\rMistral++ selected encoder: {current} tokens", end="", flush=True)
                    progress_started = True
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if not result.get("ok"):
                raise RuntimeError(result.get("error", "Comfy text generation failed."))
            return result["text"]
        except BaseException:
            _stop_worker()
            raise
        finally:
            if progress_started:
                print()
            if auto_unload:
                _stop_worker()
