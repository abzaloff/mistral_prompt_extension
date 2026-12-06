import json
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

EXTENSION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXTENSION))

import mistral_standalone_encoder as standalone


class WorkerInput:
    def write(self, payload):
        request = json.loads(payload.decode("utf-8"))
        Path(request["progress_path"]).write_text("3/64", encoding="ascii")
        Path(request["result_path"]).write_text(
            json.dumps({"ok": True, "text": "A finished prompt."}), encoding="utf-8"
        )

    def flush(self):
        pass


class StandaloneEncoderTests(unittest.TestCase):
    def test_current_choice_uses_forge_selected_encoder_file(self):
        text_path = Path("C:/Models/text_encoder/qwen3vl_4b.safetensors")
        vae_path = Path("C:/Models/vae/vae.safetensors")
        model_data = SimpleNamespace(forge_loading_parameters={
            "additional_modules": [str(text_path), str(vae_path)],
        })
        model = SimpleNamespace(forge_objects=SimpleNamespace(
            clip=SimpleNamespace(cond_stage_model=SimpleNamespace(qwen3vl_4b=object())),
        ))
        sd_models = SimpleNamespace(model_data=model_data, forge_model_reload=Mock())
        current = SimpleNamespace(get_selected_sd_model=Mock(return_value=model))

        def find_encoder(name):
            if name == text_path.name:
                return text_path.resolve()
            raise ValueError("Not a text encoder")

        with patch.dict(sys.modules, {"modules": SimpleNamespace(sd_models=sd_models),
                                      "mistral_current_encoder": current}), \
             patch.object(standalone, "encoder_path", side_effect=find_encoder):
            selected = standalone.current_encoder_name()
        self.assertEqual(selected, text_path.name)
        current.get_selected_sd_model.assert_called_once_with(model_data, sd_models.forge_model_reload)

    def test_selected_file_uses_private_worker_and_auto_unloads(self):
        process = Mock(stdin=WorkerInput())
        selected = Path("C:/Models/Clip/qwen3.5_9b.safetensors")
        progress = []
        with patch.object(standalone, "encoder_path", return_value=selected), \
             patch.object(standalone, "_start_worker", return_value=process), \
             patch.object(standalone, "_stop_worker") as stop:
            output = io.StringIO()
            with redirect_stdout(output):
                result = standalone.generate_selected(
                    "qwen3.5_9b.safetensors", "Describe the image", [], 0.7, 64, 0.9,
                    auto_unload=True, progress_callback=lambda current, total: progress.append((current, total)),
                )
        self.assertEqual(result, "A finished prompt.")
        self.assertIn("\rMistral++ selected encoder: 3/64 tokens", output.getvalue())
        self.assertEqual(progress, [(3, 64)])
        stop.assert_called_once_with()

    def test_worker_uses_private_core_and_forge_python(self):
        process = Mock()
        process.poll.return_value = None
        with patch.object(standalone, "ready", return_value=True), \
             patch.object(standalone, "_stop_worker"), \
             patch.object(standalone.subprocess, "Popen", return_value=process) as popen:
            standalone._worker = None
            worker = standalone._start_worker()
        self.assertIs(worker, process)
        self.assertEqual(popen.call_args.args[0][0], sys.executable)
        self.assertEqual(popen.call_args.kwargs["cwd"], str(standalone.CORE))
        self.assertEqual(popen.call_args.kwargs["env"]["MISTRAL_COMFY_CORE"], str(standalone.CORE))
        standalone._worker = None
        standalone._worker_key = None


if __name__ == "__main__":
    unittest.main()
