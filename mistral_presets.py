"""Store each system prompt as a UTF-8 text file."""

import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import quote, unquote

PRESETS_DIR = Path(__file__).resolve().with_name("presets")
_INVALID_FILENAME_CHAR = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_DEVICE = re.compile(r"CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³]", re.IGNORECASE)


def _file_stem(name):
    device = name.split(".")[0].rstrip()
    if name.startswith("~") or _INVALID_FILENAME_CHAR.search(name) or _WINDOWS_DEVICE.fullmatch(device):
        return "~" + quote(name, safe=" ").replace("~", "%7E")
    return name


def _preset_name(stem):
    if stem.startswith("~~"):
        try:
            return bytes.fromhex(stem[2:]).decode("utf-8") or stem
        except ValueError:
            return stem
    if stem.startswith("~"):
        name = unquote(stem[1:])
        if name and _file_stem(name) == stem:
            return name
    return stem


class PresetStore:
    def __init__(self, directory):
        self.directory = directory
        self._lock = Lock()

    def _files(self):
        return {
            _preset_name(path.stem): path
            for path in sorted(self.directory.iterdir())
            if path.suffix.lower() == ".txt" and path.is_file()
        }

    def _read(self):
        return {
            name: path.read_bytes().decode("utf-8")
            for name, path in self._files().items()
        }

    def _write(self, name, text, files):
        path = files.get(name)
        if path is None:
            path = self.directory / f"{_file_stem(name)}.txt"
            if os.path.lexists(path):
                path = self.directory / f"~~{name.encode('utf-8').hex()}.txt"
                if os.path.lexists(path):
                    raise FileExistsError(path)

        # Replace the target file atomically and leave an existing symlink in place.
        path = path.resolve()
        temp = NamedTemporaryFile(dir=path.parent, delete=False)
        temp_path = Path(temp.name)
        try:
            with temp:
                temp.write(text.encode("utf-8"))
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)

    def initialize(self, defaults, legacy):
        with self._lock:
            self.directory.mkdir(exist_ok=True)
            marker = self.directory / ".initialized"
            if marker.exists():
                return

            existing = self._read()
            source = defaults if legacy is None else legacy
            for name, text in source.items():
                if legacy is None and name in existing:
                    continue
                target = name
                suffix = 1
                while target in existing and existing[target] != text:
                    label = "imported" if suffix == 1 else f"imported {suffix}"
                    target = f"{name} ({label})"
                    suffix += 1
                if target not in existing:
                    self._write(target, text, self._files())
                    existing[target] = text
            marker.touch()

    def load(self):
        with self._lock:
            return self._read()

    def save(self, name, text, previous_name=None):
        with self._lock:
            files = self._files()
            self._write(name, text, files)
            if previous_name != name and previous_name in files:
                files[previous_name].unlink()
            return self._read()

    def duplicate(self, source_name, text):
        with self._lock:
            presets = self._read()
            name = self.unique_name(presets, f"{source_name} Copy")
            self._write(name, text or presets.get(source_name, ""), self._files())
            return name, self._read()

    def delete(self, name):
        with self._lock:
            path = self._files().get(name)
            if path is not None:
                path.unlink(missing_ok=True)
            return self._read(), path is not None

    @staticmethod
    def unique_name(presets, base_name):
        name = base_name
        suffix = 2
        while name in presets:
            name = f"{base_name} {suffix}"
            suffix += 1
        return name
