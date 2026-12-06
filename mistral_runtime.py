"""Install the pinned Comfy text backend privately inside this extension."""

import importlib
import importlib.util
from importlib import metadata
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile


EXTENSION = Path(__file__).resolve().parent
RUNTIME = EXTENSION / ".runtime"
COMFY_COMMIT = "dc9ffe6adde25671bf535e99556ca9f8085c7d0f"
CORE = RUNTIME / f"ComfyUI-{COMFY_COMMIT}"
SOURCE_URL = f"https://codeload.github.com/Comfy-Org/ComfyUI/zip/{COMFY_COMMIT}"
REQUIRED = ("comfy/sd.py", "comfy/model_management.py", "folder_paths.py")
FOLDERS = {"comfy", "comfy_extras", "comfy_api", "comfy_execution", "comfy_utils", "utils", "blueprints"}
ROOT_FILES = {"folder_paths.py", "comfyui_version.py", "node_helpers.py", "latent_preview.py",
              "cuda_malloc.py", "protocol.py", "execution.py", "nodes.py", "hook_breaker_ac10a0.py",
              "LICENSE", "LICENSE.txt"}
PACKAGES = {
    "comfy_kitchen": "comfy-kitchen", "comfy_aimdo": "comfy-aimdo==0.6.0",
    "comfy_angle": "comfy-angle", "einops": "einops", "safetensors": "safetensors",
    "transformers": "transformers", "tokenizers": "tokenizers", "sentencepiece": "sentencepiece",
    "omegaconf": "omegaconf", "yaml": "PyYAML", "huggingface_hub": "huggingface-hub",
    "accelerate": "accelerate", "kornia": "kornia", "spandrel": "spandrel",
    "torchsde": "torchsde", "av": "av", "scipy": "scipy", "psutil": "psutil",
    "pydantic": "pydantic", "PIL": "Pillow", "numpy": "numpy", "blake3": "blake3",
    "tqdm": "tqdm", "simpleeval": "simpleeval", "filelock": "filelock", "requests": "requests",
}


def ready():
    return all((CORE / name).is_file() for name in REQUIRED)


def _download_source(destination):
    request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "MistralPromptExtension/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        archive = response.read(180 * 1024 * 1024 + 1)
    if len(archive) > 180 * 1024 * 1024:
        raise RuntimeError("ComfyUI source archive exceeds the expected size.")
    archive_path = destination.parent / "comfy-source.zip"
    archive_path.write_bytes(archive)
    try:
        with zipfile.ZipFile(archive_path) as source:
            total = 0
            for entry in source.infolist():
                if entry.is_dir() or "\\" in entry.filename or ":" in entry.filename:
                    continue
                parts = PurePosixPath(entry.filename).parts
                if len(parts) < 2 or not parts[0].startswith("ComfyUI-"):
                    continue
                relative = parts[1:]
                if any(part in ("", ".", "..", ".git", "__pycache__") for part in relative):
                    continue
                if relative[0] not in FOLDERS and "/".join(relative) not in ROOT_FILES:
                    continue
                if (entry.external_attr >> 16) & 0o170000 == 0o120000:
                    continue
                total += entry.file_size
                if total > 280 * 1024 * 1024:
                    raise RuntimeError("ComfyUI extracted source exceeds the expected size.")
                target = destination.joinpath(*relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(entry) as incoming, target.open("wb") as outgoing:
                    shutil.copyfileobj(incoming, outgoing)
    finally:
        archive_path.unlink(missing_ok=True)
    if not all((destination / name).is_file() for name in REQUIRED):
        raise RuntimeError("Downloaded ComfyUI backend is incomplete.")


def _install_packages():
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("Forge Python has no PyTorch; restore Forge's own environment first.")
    missing = []
    for module, package in PACKAGES.items():
        present = importlib.util.find_spec(module) is not None
        if module == "comfy_aimdo" and present:
            try:
                present = metadata.version("comfy-aimdo") == "0.6.0"
            except metadata.PackageNotFoundError:
                present = False
        if not present:
            missing.append(package)
    if not missing:
        return
    uv = shutil.which("uv")
    commands = []
    if uv:
        commands.append([uv, "pip", "install", "--python", sys.executable,
                         "--no-deps", "--only-binary", ":all:", *missing])
    commands.append([sys.executable, "-m", "pip", "install", "--no-deps",
                     "--only-binary=:all:", *missing])
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, errors="replace")
        if result.returncode == 0:
            importlib.invalidate_caches()
            return
        print(f"Mistral++: dependency installation failed: {result.stderr[-1200:]}", flush=True)
    raise RuntimeError("Could not install Comfy text backend dependencies in Forge Python.")


def install():
    _install_packages()
    if ready():
        return
    RUNTIME.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mistral_comfy_", dir=RUNTIME) as temporary:
        staged = Path(temporary) / "ComfyUI"
        staged.mkdir()
        print("Mistral++: downloading the pinned private Comfy text backend...", flush=True)
        _download_source(staged)
        if CORE.exists():
            if CORE.resolve().parent != RUNTIME.resolve():
                raise RuntimeError("Unexpected Comfy backend location; refusing to replace it.")
            shutil.rmtree(CORE)
        os.replace(staged, CORE)
    print(f"Mistral++: private Comfy backend ready at {CORE}", flush=True)
