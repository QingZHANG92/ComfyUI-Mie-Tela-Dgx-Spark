import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from _comfy_stubs import load_plugin_module

output = load_plugin_module("output_latent")
loader = output.TelaLoadLatentFromOutput


class OutputLatentTest(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.base / "custom-output"
        self.enterContext(patch.object(output.folder_paths, "get_output_directory", return_value=str(self.root)))

    def test_choices_are_relative_and_rebuilt_after_save(self):
        def choices():
            return loader.define_schema().inputs[0]["options"]

        self.assertEqual(choices(), [output.SELECT])
        folder = self.root / "latents" / "白猫 01"
        folder.mkdir(parents=True)
        (folder / "cat.latent").touch()
        (folder / "cat.mp4").touch()
        (self.root / "audio.latent").touch()
        self.assertEqual(choices(), [output.SELECT, "audio.latent", "latents/白猫 01/cat.latent"])
        self.assertIs(loader.validate_inputs("latents/白猫 01/cat.latent"), True)
        (self.root / "audio.latent").unlink()
        self.assertNotIn("audio.latent", choices())
        self.assertIn("Refresh Latents", loader.validate_inputs("audio.latent"))

    def test_reject_invalid_api_values(self):
        self.root.mkdir()
        (self.base / "outside.latent").touch()
        (self.root / "data.txt").touch()
        (self.root / "folder.latent").mkdir()
        for value in (output.SELECT, "", None, 42, "../outside.latent", r"..\outside.latent",
                      "data.txt", "folder.latent", "a.latent [input]", "x\x00.latent",
                      str(self.base / "outside.latent"), "C:/x.latent", "//server/share/x.latent"):
            with self.subTest(value=value):
                self.assertIsInstance(loader.validate_inputs(value), str)
                with self.assertRaises(ValueError):
                    output.output_path(value)

    def test_links_cannot_escape_output(self):
        self.root.mkdir()
        outside = self.base / "other"
        outside.mkdir()
        (outside / "secret.latent").touch()
        linked = ["folder/secret.latent"]
        if os.name == "nt":
            # Creating directory junctions does not require Windows symlink privileges.
            import _winapi
            _winapi.CreateJunction(str(outside), str(self.root / "folder"))
        else:
            (self.root / "folder").symlink_to(outside, target_is_directory=True)
            (self.root / "file.latent").symlink_to(outside / "secret.latent")
            linked.append("file.latent")
        self.assertEqual(output.output_latents(), [])
        for value in linked:
            self.assertIsInstance(loader.validate_inputs(value), str)

    def test_native_loading_and_file_replacement(self):
        (self.root / "a").mkdir(parents=True)
        path = self.root / "a" / "video.latent"
        path.write_bytes(b"first")
        name = "a/video.latent"
        before = loader.fingerprint_inputs(name)
        path.write_bytes(b"other")
        os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 2000000000))
        self.assertNotEqual(before, loader.fingerprint_inputs(name))
        native = Mock()
        samples = {"samples": object()}
        native.LoadLatent.return_value.load.return_value = (samples,)
        with patch.dict(sys.modules, nodes=native):
            self.assertIs(loader.execute(name).args[0], samples)
        native.LoadLatent.return_value.load.assert_called_once_with("a/video.latent [output]")
