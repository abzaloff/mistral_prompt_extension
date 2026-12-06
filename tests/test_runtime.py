import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mistral_runtime as runtime


class RuntimeInstallTests(unittest.TestCase):
    def test_extracts_only_private_backend_files(self):
        archive = io.BytesIO()
        prefix = "ComfyUI-" + runtime.COMFY_COMMIT
        with zipfile.ZipFile(archive, "w") as output:
            for name in runtime.REQUIRED:
                output.writestr(f"{prefix}/{name}", name)
            output.writestr(f"{prefix}/main.py", "server entrypoint")
            output.writestr(f"{prefix}/models/weight.safetensors", "model")
            output.writestr(f"{prefix}/comfy/../../outside.py", "traversal")
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "ComfyUI"
            target.mkdir()
            with patch.object(runtime.urllib.request, "urlopen", return_value=io.BytesIO(archive.getvalue())):
                runtime._download_source(target)
            self.assertTrue(all((target / name).is_file() for name in runtime.REQUIRED))
            self.assertFalse((target / "main.py").exists())
            self.assertFalse((target / "models").exists())
            self.assertFalse((target.parent / "outside.py").exists())


if __name__ == "__main__":
    unittest.main()
