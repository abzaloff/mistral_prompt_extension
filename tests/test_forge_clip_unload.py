"""Check that CLIP-only offload leaves Forge's image model loaded."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mistral_standalone_encoder as standalone


class ForgeClipUnloadTests(unittest.TestCase):
    def test_only_clip_is_released_and_image_model_remains_selected(self):
        clip_weights = object()
        unet_weights = object()
        vae_weights = object()
        clip_patcher = SimpleNamespace(model=clip_weights, load_device="cuda")
        entries = [SimpleNamespace(model=SimpleNamespace(model=weights))
                   for weights in (unet_weights, clip_weights, vae_weights)]
        sd_model = SimpleNamespace(forge_objects=SimpleNamespace(
            clip=SimpleNamespace(patcher=clip_patcher)))
        model_data = SimpleNamespace(sd_model=sd_model)

        def free_memory(_required, _device, *, keep_loaded):
            for entry in list(entries):
                if entry not in keep_loaded:
                    entries.remove(entry)

        memory = SimpleNamespace(current_loaded_models=entries, free_memory=Mock(side_effect=free_memory))
        with patch.dict(sys.modules, {
            "backend": SimpleNamespace(memory_management=memory),
            "modules": SimpleNamespace(sd_models=SimpleNamespace(model_data=model_data)),
        }):
            self.assertTrue(standalone.unload_forge_text_encoder())

        self.assertIs(model_data.sd_model, sd_model)
        self.assertEqual([entry.model.model for entry in entries], [unet_weights, vae_weights])
        self.assertEqual(memory.free_memory.call_args.args, (1e30, "cuda"))

    def test_already_offloaded_clip_does_not_unload_other_models(self):
        clip_patcher = SimpleNamespace(model=object(), load_device="cuda")
        entries = [SimpleNamespace(model=SimpleNamespace(model=object()))]
        sd_model = SimpleNamespace(forge_objects=SimpleNamespace(
            clip=SimpleNamespace(patcher=clip_patcher)))
        memory = SimpleNamespace(current_loaded_models=entries, free_memory=Mock())
        with patch.dict(sys.modules, {
            "backend": SimpleNamespace(memory_management=memory),
            "modules": SimpleNamespace(sd_models=SimpleNamespace(
                model_data=SimpleNamespace(sd_model=sd_model))),
        }):
            self.assertFalse(standalone.unload_forge_text_encoder())
        memory.free_memory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
