"""Stop a CLIP worker without affecting another UI session."""

import io
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mistral_standalone_encoder as standalone
from mistral_cancellation import CancellationToken, GenerationCancelled, GenerationRegistry


class WaitingProcess:
    def __init__(self):
        self.stdin = io.BytesIO()
        self.returncode = None
        self.terminated = threading.Event()

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 1
        self.terminated.set()

    def wait(self, timeout=None):
        return self.returncode


class CancellationTests(unittest.TestCase):
    def test_stop_terminates_real_child_process(self):
        process = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        standalone._worker = process
        try:
            token = CancellationToken()
            token.set_cancel_action(standalone._stop_worker)
            token.cancel()
            self.assertIsNotNone(process.poll())
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            standalone._worker = None
            standalone._worker_key = None

    def test_stop_terminates_private_worker(self):
        token = CancellationToken()
        process = WaitingProcess()
        started = threading.Event()
        errors = []

        def start_worker():
            started.set()
            return process

        def run():
            try:
                standalone.generate_selected("encoder.safetensors", "Describe", [], 0.7, 64, 1,
                                             cancel_token=token)
            except BaseException as exc:
                errors.append(exc)

        standalone._worker = process
        try:
            with patch.object(standalone, "encoder_path", return_value=Path("encoder.safetensors")), \
                 patch.object(standalone, "_start_worker", side_effect=start_worker):
                thread = threading.Thread(target=run)
                thread.start()
                self.assertTrue(started.wait(5))
                token.cancel()
                thread.join(5)
                self.assertFalse(thread.is_alive())
        finally:
            standalone._worker = None
            standalone._worker_key = None

        self.assertTrue(process.terminated.is_set())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], GenerationCancelled)

    def test_stop_is_scoped_to_ui_session(self):
        registry = GenerationRegistry()
        first = registry.begin(("txt2img", "first"))
        second = registry.begin(("txt2img", "second"))
        registry.stop(("txt2img", "first"))
        with self.assertRaises(GenerationCancelled):
            first.raise_if_cancelled()
        second.raise_if_cancelled()
        registry.finish(("txt2img", "first"), first)
        registry.finish(("txt2img", "second"), second)


if __name__ == "__main__":
    unittest.main()
