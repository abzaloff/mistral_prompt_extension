"""Forge startup installer for the private text-generation backend."""

from mistral_runtime import install

try:
    install()
except Exception as exc:
    print(f"Mistral++: private Comfy backend setup failed: {type(exc).__name__}: {exc}", flush=True)
