"""Check that status updates do not replace the generated prompt."""

import ast
import inspect
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from mistral_cancellation import GenerationCancelled, GenerationRegistry


class FetchPromptStatusTests(unittest.TestCase):
    def test_encoder_progress_returns_prompt_text(self):
        source = Path(__file__).resolve().parents[1] / "scripts" / "mistral_prompt.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        script = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Script")
        ui = next(node for node in script.body if isinstance(node, ast.FunctionDef) and node.name == "ui")
        fetch = next(node for node in ast.walk(ui) if isinstance(node, ast.FunctionDef) and node.name == "fetch_prompt")

        updates = []

        def send_model(_model, _prompt, _images, _temp, _max_tokens, _top_p,
                       progress_callback=None, cancel_token=None):
            progress_callback(78, 4096)
            return "A red fox"

        registry = GenerationRegistry()
        namespace = {
            "gr": SimpleNamespace(Progress=lambda: lambda *_args, **_kwargs: None, Request=object),
            "time": time,
            "generation_registry": registry,
            "GenerationCancelled": GenerationCancelled,
            "request_key": lambda request: ("txt2img", getattr(request, "session_hash", None)),
            "normalize_model_choice": lambda name: ("current", name),
            "build_prompt_for_request": lambda initial, source: initial + source,
            "stitch_images": lambda images: images,
            "send_to_selected_model": send_model,
            "shared": SimpleNamespace(opts=SimpleNamespace(mistral_auto_unload_models=False)),
        }
        exec(compile(ast.Module(body=[fetch], type_ignores=[]), str(source), "exec"), namespace)
        fetch_prompt = namespace["fetch_prompt"]

        result = fetch_prompt("current", [], False, "Describe", "", "", 0.7, 4096, 1,
                              progress=lambda value, **kwargs: updates.append((value, kwargs)),
                              request=SimpleNamespace(session_hash="test"))
        self.assertFalse(inspect.isgeneratorfunction(fetch_prompt))
        self.assertEqual(result, "A red fox")
        self.assertEqual(updates, [((78, 4096), {"desc": "78/4096", "unit": ""})])
        self.assertIsNone(registry.stop(("txt2img", "test")))


if __name__ == "__main__":
    unittest.main()
