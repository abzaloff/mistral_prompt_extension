import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mistral_presets import PresetStore


class PresetStoreTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name) / "presets"
        self.store = PresetStore(self.directory)

    def test_import_survives_config_removal_and_does_not_restore_deleted_presets(self):
        defaults = {"Default": "Default system prompt"}
        legacy = {"Пейзаж": "Первая строка\r\nВторая строка", "Пустой": ""}
        self.store.initialize(defaults, legacy)
        self.assertEqual((self.directory / "Пейзаж.txt").read_bytes(), legacy["Пейзаж"].encode())

        restarted = PresetStore(self.directory)
        restarted.initialize(defaults, None)
        self.assertEqual(restarted.load(), legacy)
        self.assertTrue(restarted.delete("Пейзаж")[1])
        restarted.initialize(defaults, legacy)
        self.assertEqual(restarted.load(), {"Пустой": ""})

    def test_retry_finishes_import_without_overwriting_or_duplicating_files(self):
        self.directory.mkdir()
        (self.directory / "Prompt.txt").write_text("Local edit", encoding="utf-8")
        (self.directory / "Prompt (imported).txt").write_text("Old setting", encoding="utf-8")
        legacy = {"Prompt": "Old setting", "New prompt": "Other old setting"}

        self.store.initialize({}, legacy)

        self.assertEqual(self.store.load(), {**legacy, "Prompt": "Local edit", "Prompt (imported)": "Old setting"})

    def test_file_edits_and_editor_operations_round_trip_escaped_names(self):
        self.store.initialize({"Default": "Default text"}, None)
        name = "~CON: test / пример"
        self.assertEqual(self.store.save(name, "Saved text", "Default"), {name: "Saved text"})
        self.assertFalse((self.directory / "Default.txt").exists())
        path, = self.directory.glob("*.txt")
        path.write_text("Edited on disk", encoding="utf-8")
        copy, presets = self.store.duplicate(name, "")
        self.assertEqual(presets, {name: "Edited on disk", copy: "Edited on disk"})
        self.assertEqual(self.store.delete(copy), ({name: "Edited on disk"}, True))

    def test_edits_linked_presets_and_keeps_target_on_delete(self):
        self.store.initialize({}, None)
        target = self.directory.parent / "Shared.txt"
        target.write_text("Shared prompt", encoding="utf-8")
        link = self.directory / "Linked.txt"
        try:
            link.symlink_to(target)
            (self.directory / "Missing.txt").symlink_to(self.directory.parent / "Missing.txt")
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows file symlink creation requires Developer Mode or permission")
            raise

        self.assertEqual(self.store.load(), {"Linked": "Shared prompt"})
        self.assertEqual(self.store.save("Linked", "Shared edit", "Linked"), {"Linked": "Shared edit"})
        self.assertEqual(target.read_text(encoding="utf-8"), "Shared edit")
        self.assertTrue(link.is_symlink())
        self.assertEqual(self.store.duplicate("Linked", "")[1]["Linked Copy"], "Shared edit")
        self.assertTrue(self.store.delete("Linked")[1])
        self.assertFalse(link.is_symlink())
        self.assertEqual(target.read_text(encoding="utf-8"), "Shared edit")
