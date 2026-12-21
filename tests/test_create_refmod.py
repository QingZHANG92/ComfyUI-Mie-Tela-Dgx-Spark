from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from _comfy_stubs import load_plugin_module

create = load_plugin_module("create_refmod")
node = create.TelaCreateRefMod


class TestCreateRefMod(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(create.folder_paths, "models_dir", self.root, create=True))
        self.enterContext(patch.object(create, "find_executable", return_value=self.root / "tela"))
        self.enterContext(patch.object(create, "tela_subprocess_env", return_value={}))
        self.enterContext(patch.object(create, "prepare_vram_for_subprocess"))
        self.run_cli = self.enterContext(patch.object(create, "run_output_process", side_effect=self.produce))
        self.image = torch.ones(1, 8, 8, 3)
        self.audio = {"sample_rate": 24000, "waveform": torch.ones(1, 1, 2400)}

    def produce(self, argv, output, *_args, cwd, env):
        self.assertEqual(argv[1], "refmod")
        self.assertEqual(cwd / argv[-1], output)
        self.refs = [argv[i + 1] for i, flag in enumerate(argv) if flag == "--ref"]
        output.write_bytes(b"baked")

    def test_standalone_and_direct_options(self):
        schema = node.define_schema()
        self.assertTrue(schema.is_output_node)
        self.assertEqual([o["id"] for o in schema.outputs], ["options", "filename"])
        other = object()
        before = {"refmod_entries": (other,), "vram_budget": "auto"}
        batch = self.image.repeat(2, 1, 1, 1)
        result = node.execute(filename="白猫.safetensors", video_vae="video", audio_vae="audio",
                              reference_images={"ref_image_3": self.image, "ref_image_1": batch},
                              reference_audio=self.audio, options=before, retention=.7, megapixels=.75)
        opts, saved = result.args
        self.assertEqual(saved, "白猫.safetensors")
        self.assertEqual(before["refmod_entries"], (other,))
        self.assertIs(opts["refmod_entries"][0], other)
        entry = opts["refmod_entries"][1]
        self.assertEqual(entry.source, self.root / "refmods" / saved)
        self.assertEqual(entry.source.read_bytes(), b"baked")
        self.assertEqual((entry.strength, entry.copies), (1., 1))
        self.assertEqual([Path(s).name for s in self.refs],
                         ["ref-0.png:0.75mp", "ref-1.png:0.75mp", "ref-2.png:0.75mp", "audio.wav"])
        self.assertFalse(Path(self.refs[-1]).parent.exists())
        cmd, output = self.run_cli.call_args.args[:2]
        self.assertEqual(cmd[cmd.index("--retention") + 1], "0.7")
        self.assertNotIn("--frames", cmd)
        self.assertFalse(output.exists())

    def test_voice_only_and_no_overwrite(self):
        root = self.root / "refmods"
        root.mkdir()
        (root / "voice.safetensors").write_bytes(b"original")
        result = node.execute(filename="voice", audio_vae="audio", reference_audio=self.audio, max_seconds=5)
        self.assertEqual(result.args[1], "voice_001.safetensors")
        self.assertEqual((root / "voice.safetensors").read_bytes(), b"original")
        cmd = self.run_cli.call_args.args[0]
        self.assertNotIn("--video-vae", cmd)
        self.assertEqual(cmd[cmd.index("--max-seconds") + 1], "5")

    def test_video_only_and_batch_video(self):
        for source in (object(), self.image):
            with patch.object(create, "video_source", return_value=self.root / "film.mp4"), \
                    patch.object(load_plugin_module("cli_media"), "_components_to_file") as export:
                node.execute(filename="motion", reference_video=source, video_vae="video", max_frames=22)
                cmd = self.run_cli.call_args.args[0]
                self.assertNotIn("--audio-vae", cmd)
                self.assertEqual(cmd[cmd.index("--frames") + 1], "22")
                self.assertEqual(len(self.refs), 1)
                if isinstance(source, torch.Tensor):
                    self.assertEqual(export.call_args.args[0].frame_rate, 24)
                    self.assertTrue(self.refs[0].endswith("video.mkv:1mp"))

    def test_no_escape_and_missing_inputs(self):
        for name in ("", "../escape", "a/b", "a\\b", "C:voice", ".safetensors", "a\x00b"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "filename"):
                node.execute(filename=name, reference_audio=self.audio, audio_vae="audio")
        for kwargs, message in [({}, "Connect"), ({"reference_audio": self.audio}, "Audio VAE"),
                                ({"reference_images": {"ref_image_0": self.image}}, "Video VAE"),
                                ({"reference_video": self.image, "retention": 2}, "retention")]:
            with self.assertRaisesRegex(ValueError, message):
                node.execute(filename="a", **kwargs)
        self.run_cli.assert_not_called()

    def test_failure_never_publishes_partial_file(self):
        def fail(*args, **kwargs):
            self.produce(*args, **kwargs)
            raise RuntimeError("upstream error")
        self.run_cli.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "upstream error"):
            node.execute(filename="bad", reference_images={"ref_image_0": self.image}, video_vae="video")
        self.assertFalse(self.run_cli.call_args.args[1].exists())
        self.assertFalse((self.root / "refmods").exists())
