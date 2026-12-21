import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from _comfy_stubs import load_plugin_module

media = load_plugin_module("media_tools")
installer = load_plugin_module("install")


class MediaToolsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, {"PATH": ""}))
        for name in ("TELA_FFMPEG", "TELA_FFPROBE"):
            os.environ.pop(name, None)
        self.enterContext(patch("platform.machine", return_value="x86_64"))

    def put(self, folder, name):
        path = folder / media.filename(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")
        path.chmod(0o755)
        return str(path)

    def test_discovery_priority_and_child_environment(self):
        exe = self.root / "tela" / "bin" / "tela"
        manual = self.root / ".runtime/ffmpeg/bin"
        probe = self.put(manual, "ffprobe")
        managed = self.root / ".runtime/ffmpeg" / media.package()["folder"] / "bin"
        self.put(managed, "ffprobe")
        av = self.put(exe.parent, "ffmpeg")
        env = media.media_env(self.root, exe)
        self.assertEqual(env["TELA_FFPROBE"], probe)
        self.assertEqual(env["TELA_FFMPEG"], av)
        self.assertIn(str(manual), env["PATH"].split(os.pathsep))
        self.assertEqual(os.environ["PATH"], "")
        self.assertNotIn("TELA_FFMPEG", os.environ)
        system = self.root / "system with spaces"
        system_ffmpeg = self.put(system, "ffmpeg")
        os.environ["PATH"] = str(system)
        self.assertEqual(media.media_env(self.root, exe)["TELA_FFMPEG"], system_ffmpeg)
        os.environ["TELA_FFMPEG"] = av
        self.assertEqual(media.media_env(self.root, exe)["TELA_FFMPEG"], av)
        self.assertEqual(media.media_env(self.root, exe)["PATH"].split(os.pathsep)[0], str(exe.parent))

    def test_probe_cache_invalidation_and_failed_binary_repair(self):
        folder = self.root / "system"
        os.environ["PATH"] = str(folder)
        for tool in media.TOOLS:
            self.put(folder, tool)
        media._probe_cached.cache_clear()
        def check(tool, path):
            return "invalid" if Path(path).read_bytes() == b"bad" else None
        with patch.object(media, "probe_tool", side_effect=check) as probe, patch.object(media.time, "monotonic", return_value=5):
            for _ in range(2):
                self.assertTrue(media.media_status(self.root)["ready"])
            self.assertEqual(probe.call_count, 2)
            (folder / media.filename("ffmpeg")).write_bytes(b"bad")
            status = media.media_status(self.root)
            self.assertEqual(probe.call_count, 3)
            self.assertFalse(status["ready"])
            self.assertIsNotNone(status["package"])
            manual = self.root / ".runtime/ffmpeg/bin"
            override = self.put(manual, "ffmpeg")
            self.assertEqual(media.media_status(self.root)["paths"]["ffmpeg"], override)
            Path(override).unlink()
            managed = self.root / ".runtime/ffmpeg" / status["package"]["folder"] / "bin"
            fixed = self.put(managed, "ffmpeg")
            self.assertTrue(media.media_status(self.root)["ready"])
            env = media.media_env(self.root, self.root / "tela")
            self.assertEqual(env["TELA_FFMPEG"], fixed)
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(managed))
            os.environ["TELA_FFMPEG"] = str(folder / media.filename("ffmpeg"))
            self.assertIn("TELA_FFMPEG", media.media_status(self.root)["errors"]["ffmpeg"])

    def test_retire_only_unmodified_managed_builds(self):
        home = self.root / ".runtime/ffmpeg"
        for name in ("old", "current", "manual", "modified", "extra"):
            stage = home / "stage"
            for tool in media.TOOLS:
                self.put(stage / "bin", tool)
            (stage / "LICENSE.txt").write_text("license")
            media.publish_tools(stage, home / ("ffmpeg-" + name))
        (home / "ffmpeg-manual" / media.MANIFEST).unlink()
        (home / "ffmpeg-modified" / "LICENSE.txt").write_text("other")
        (home / "ffmpeg-extra" / "notes").write_text("user")
        media.retire_previous(home, home / "ffmpeg-current")
        self.assertFalse((home / "ffmpeg-old").exists())
        for name in ("current", "manual", "modified", "extra"):
            self.assertTrue((home / ("ffmpeg-" + name) / "bin" / media.filename("ffmpeg")).exists())

    def test_legacy_mp4_preflight(self):
        backend = load_plugin_module("backend")
        with patch.object(backend, "run_output_process") as run:
            with self.assertRaisesRegex(RuntimeError, "Tela Check Runtime"):
                backend.run_render([str(self.root / "tela")], self.root / "out.mp4", lambda: None)
            run.assert_not_called()

    def test_no_download_on_unsupported_machine(self):
        with patch("platform.machine", return_value="aarch64"):
            status = media.media_status(self.root)
            self.assertIsNone(status["package"])
            self.assertFalse(status["install_supported"])
            with self.assertRaises(RuntimeError):
                media.install_tools(self.root, self.fail)

    def test_verified_import_whitelist_and_cleanup(self):
        for platform in ("linux", "win32"):
            with patch.object(media.sys, "platform", platform):
                pkg = media.package()
                file = self.root / pkg["name"]
                members = ["LICENSE.txt", "bin/ffplay", "../../escape",
                           *("bin/" + media.filename(t) for t in media.TOOLS)]
                if platform == "win32":
                    with zipfile.ZipFile(file, "w") as arc:
                        for name in members:
                            arc.writestr(pkg["folder"] + "/" + name, b"demo")
                else:
                    with tarfile.open(file, "w:xz") as arc:
                        for name in members:
                            member = tarfile.TarInfo(pkg["folder"] + "/" + name)
                            member.size = 4
                            arc.addfile(member, io.BytesIO(b"demo"))
                pkg.update(size=file.stat().st_size, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
                home = self.root / ".runtime/ffmpeg"
                target = home / pkg["folder"]
                with patch.object(media, "package", return_value=pkg), patch.object(media, "probe_tool") as probe:
                    with patch.dict(pkg, sha256="0" * 64), self.assertRaisesRegex(RuntimeError, "SHA-256"):
                        media.install_tools(self.root, lambda e: None, archive=file)
                    probe.assert_not_called()
                    probe.return_value = "bad build"
                    with self.assertRaisesRegex(RuntimeError, "bad build"):
                        media.install_tools(self.root, lambda e: None, archive=file)
                    self.assertFalse(target.exists())
                    self.assertFalse(list(home.glob("install-*")))
                    probe.return_value = None
                    events = []
                    media.install_tools(self.root, events.append, archive=file)
                    self.assertEqual(events[0]["phase"], "confirm")
                    self.assertEqual({p.name for p in (target / "bin").iterdir()},
                                     {media.filename(t) for t in media.TOOLS})
                    self.assertTrue((target / "LICENSE.txt").exists())
                    self.assertFalse(list(self.root.rglob("escape")))
                    self.assertTrue(file.exists())
                    ffprobe = target / "bin" / media.filename("ffprobe")
                    manifest = target / media.MANIFEST
                    expected = manifest.read_bytes()
                    manifest.unlink()
                    media.install_tools(self.root, events.append, archive=file)
                    self.assertEqual(manifest.read_bytes(), expected)
                    manifest.unlink()
                    ffprobe.unlink()
                    media.install_tools(self.root, events.append, archive=file)
                    self.assertEqual(ffprobe.read_bytes(), b"demo")
                    self.assertEqual(manifest.read_bytes(), expected)
                    manifest.write_bytes(b"{}")
                    ffprobe.write_bytes(b"custom")
                    with self.assertRaisesRegex(RuntimeError, "Existing file differs"):
                        media.install_tools(self.root, events.append, archive=file)
                    self.assertEqual(ffprobe.read_bytes(), b"custom")
                    self.assertEqual(manifest.read_bytes(), b"{}")

    def test_windows_rename_denied_for_import_and_download(self):
        denied = PermissionError("Access denied")
        denied.winerror = 5
        with patch.object(media.sys, "platform", "win32"):
            pkg = media.package()
            file = self.root / pkg["name"]
            with zipfile.ZipFile(file, "w") as archive:
                for name in media.tool_files():
                    archive.writestr(pkg["folder"] + "/" + name, name.encode())
            pkg.update(size=file.stat().st_size, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
            for mode in ("import", "download", "blocked"):
                root = self.root / mode
                target = root / ".runtime/ffmpeg" / pkg["folder"]
                events = []
                with (self.subTest(mode=mode), patch.object(media, "package", return_value=pkg),
                      patch.object(media, "probe_tool", return_value=None),
                      patch.object(media, "download_archive", side_effect=lambda url, p, *a, **kw: p.write_bytes(file.read_bytes())),
                      patch.object(installer, "sleep"), patch.object(Path, "rename", side_effect=denied) as move):
                    if mode == "blocked":
                        with patch.object(installer, "copy_verified_directory", side_effect=denied), \
                             self.assertRaisesRegex(RuntimeError, "ffmpeg.exe and ffprobe.exe") as caught:
                            media.install_tools(root, events.append, archive=file)
                        self.assertIn(str(target.parent / "bin"), str(caught.exception))
                        self.assertFalse(target.exists())
                        continue
                    media.install_tools(root, events.append, archive=file if mode == "import" else None)
                    self.assertGreater(move.call_count, 1)
                    self.assertEqual(events[-1]["phase"], "publish_copy")
                    for name in media.tool_files():
                        self.assertEqual((target / name).read_bytes(), name.encode())
                    self.assertTrue((target / media.MANIFEST).is_file())
                    # A simulated Windows ZIP has no POSIX execute bits. On Linux,
                    # make its dummy executables discoverable before testing the marker.
                    if os.name == "posix":
                        for tool in media.TOOLS:
                            (target / "bin" / media.filename(tool)).chmod(0o755)
                    self.assertEqual(set(media.resolve_tools(root)), set(media.TOOLS))
                    (target / media.COPY_PENDING).touch()
                    self.assertEqual(media.resolve_tools(root), {})
                    self.assertFalse(list(target.parent.glob("install-*")))

    def test_short_download_does_not_install_or_run_tools(self):
        def truncated(url, path, on_progress, **kwargs):
            path.write_bytes(b"truncated")
        with (patch.object(media, "download_archive", side_effect=truncated),
              patch.object(media, "probe_tool") as probe,
              self.assertRaisesRegex(RuntimeError, "Incomplete FFmpeg archive")):
            media.install_tools(self.root, lambda e: None)
        probe.assert_not_called()
        self.assertFalse(list((self.root / ".runtime/ffmpeg").iterdir()))

    def test_download_cancelled_before_writing(self):
        def decline(event):
            self.assertEqual(event["phase"], "confirm")
            raise InterruptedError
        with patch.object(media, "download_archive") as download, self.assertRaises(InterruptedError):
            media.install_tools(self.root, decline)
        download.assert_not_called()
        self.assertFalse((self.root / ".runtime").exists())
