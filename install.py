"""Forge startup setup for local presets and the private text-generation backend."""

from mistral_presets import PRESETS_DIR
from mistral_runtime import install

try:
    PRESETS_DIR.mkdir(exist_ok=True)
except OSError as exc:
    print(f"Mistral++: preset folder setup failed: {exc}", flush=True)

try:
    install()
except Exception as exc:
    print(f"Mistral++: private Comfy backend setup failed: {type(exc).__name__}: {exc}", flush=True)
