import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

EXTENSION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXTENSION))

import mistral_standalone_encoder as standalone


class WorkerInput:
    def write(self, payload):
        request = json.loads(payload.decode("utf-8"))
        Path(request["result_path"]).write_text(
            json.dumps({"ok": True, "text": "A finished prompt."}), encoding="utf-8"
        )

    def flush(self):
        pass


class StandaloneEncoderTests(unittest.TestCase):
    def test_selected_file_uses_private_worker_and_auto_unloads(self):
        process = Mock(stdin=WorkerInput())
        selected = Path("C:/Models/Clip/qwen3.5_9b.safetensors")
        with patch.object(standalone, "encoder_path", return_value=selected), \
             patch.object(standalone, "_start_worker", return_value=process), \
             patch.object(standalone, "_stop_worker") as stop:
            result = standalone.generate_selected(
                "qwen3.5_9b.safetensors", "Describe the image", [], 0.7, 64, 0.9,
                auto_unload=True, comfy_core="C:/ComfyUI", comfy_python="C:/ComfyUI/python.exe",
            )
        self.assertEqual(result, "A finished prompt.")
        stop.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
