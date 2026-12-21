import hashlib
import io
import json
import pathlib
import runpy
import shutil
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import install


class RuntimeInstallTest(unittest.TestCase):
    def test_download_rejects_insecure_or_local_urls_before_opening(self):
        with patch.object(install, "urlopen") as fetch:
            for url in ("http://example.org/archive", "file:///archive", "https:///archive"):
                with self.subTest(url=url), self.assertRaisesRegex(ValueError, "HTTPS"):
                    install.download_archive(url, pathlib.Path("unused"))
            fetch.assert_not_called()

    def test_cleanup_requires_explicit_apply_and_ownership(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(install.os.environ, {}, clear=False):
            root = pathlib.Path(tmp).resolve()
            runtime = root / ".runtime"
            shutil.copy(pathlib.Path(install.__file__).with_name("runtime_release.json"), root)
            catalog = install.load_runtime_release(root)
            if not catalog:
                self.skipTest("No release on this platform")
            folders = {}
            for item in install.approved_runtime_releases(catalog):
                key = install.runtime_key(item)
                if key not in ("v0.5.20", "v0.5.19", "v0.5.18", "v0.5.16", "v0.5.8", "v0.5.19-cu134"):
                    continue
                path = folders[key] = install.runtime_directory(runtime, item)
                for name in install.required_runtime_files(item):
                    (path / name).parent.mkdir(parents=True, exist_ok=True)
                    (path / name).touch()
                if key != "v0.5.16":
                    (path / install.INSTALLED_RELEASE).write_text(json.dumps(item))
            install.activate_runtime(runtime, "v0.5.20", "v0.5.19")
            install.os.environ.pop("TELA_HOME", None)
            install.os.environ["TELA_EXECUTABLE"] = str(folders["v0.5.8"] / "bin" / "tela")
            abandoned = runtime / "install-abandoned"
            abandoned.mkdir()
            (abandoned / install.ABANDONED_STAGE).touch()
            (runtime / "install-busy").mkdir()
            (runtime / "backup.zip").touch()
            retired = folders.pop("v0.5.18")
            self.assertCountEqual(install.cleanup_candidates(root, catalog), [abandoned, retired])
            (runtime / "active.json").write_text("{}")
            self.assertFalse(install.cleanup_candidates(root, catalog))
            (runtime / "active.json").unlink()
            (runtime / install.ACTIVE_RELEASE).write_text("broken")
            with redirect_stderr(io.StringIO()):
                self.assertFalse(install.cleanup_candidates(root, catalog))
            install.activate_runtime(runtime, "v0.5.20", "v0.5.19")
            with redirect_stdout(io.StringIO()):
                install.cleanup_runtime(root)
                self.assertTrue(abandoned.exists() and retired.exists())
                install.cleanup_runtime(root, apply=True)
            self.assertFalse(abandoned.exists() or retired.exists())
            for path in (*folders.values(), runtime / "install-busy", runtime / "backup.zip"):
                self.assertTrue(path.exists(), str(path))

    def test_capability_review_for_every_published_runtime(self):
        manifest = json.loads(pathlib.Path(install.__file__).with_name("runtime_release.json").read_text())
        for releases in manifest.values():
            for item in releases:
                key = (item["version"][1:], item["abi"])
                self.assertIn(key, install.RUNTIME_FEATURES)
                features = install.runtime_features(*key)
                if "replay_audio" in features or "resident" in features:
                    self.assertIn("native_replay", features)
        self.assertFalse(install.runtime_features("0.5.99", 5))
        self.assertFalse(install.runtime_features("0.5.21", 4))
        self.assertEqual(install.runtime_features("v0.5.21", 5),
                         {"unified_library", "resident", "native_replay", "replay_audio", "native_upscale", "ram_budget", "gpu_limit"})
        self.assertFalse(install.runtime_features("0.5.20", 4))
        self.assertIn("window_audio", install.runtime_features("0.5.19", 5))
        self.assertIn("native_upscale", install.runtime_features("0.5.20", 5))
        previous = install.runtime_features("0.5.22", 5)
        self.assertNotIn("spectral", previous)
        self.assertEqual(install.runtime_features("0.5.23", 5), previous | {"spectral"})
        self.assertEqual(install.runtime_features("0.5.25", 5),
                         install.runtime_features("0.5.24", 5) | {"strict_fastpath", "hf_cache"})
        self.assertEqual(install.runtime_features("0.5.26", 5), install.runtime_features("0.5.25", 5) | {"progress_pass"})
        self.assertFalse(install.runtime_features("0.5.26", 4))
        self.assertIsNone(install.cuda_build_error("cu128", None))
        self.assertIsNone(install.cuda_build_error("cu128", 12000))
        self.assertIn("CUDA 12", install.cuda_build_error("cu128", 11080))

    def test_rollback_persists_until_explicit_update(self):
        older = self.bundle()
        newer = self.bundle("assets/qwen3vl-act-scales.safetensors")
        legacy = dict(self.release(older), abi=2)
        latest = dict(self.release(newer), version="v0.5.1", abi=4, older=[legacy])
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            runtime = root / ".runtime"
            archive = root / latest["name"]
            archive.write_bytes(older)
            old = install.install_runtime(runtime, legacy, offline_archive=archive)
            archive.write_bytes(newer)
            new = install.install_runtime(runtime, latest, offline_archive=archive)
            with patch.object(install, "load_runtime_release", return_value=latest):
                self.assertEqual(install.rollback_runtime(root), old)
                self.assertEqual(install.managed_runtime(runtime, latest)[0], old)
                verify = unittest.mock.Mock(return_value=4)
                self.assertEqual(install.update_runtime(root, verify=verify), new)
                verify.assert_called_once_with(new, latest)
                self.assertEqual(install.managed_runtime(runtime, latest)[0], new)

    def test_manager_install_keeps_an_existing_runtime_without_network(self):
        data = self.bundle()
        release = self.release(data)
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            archive = root / release["name"]
            archive.write_bytes(data)
            install.install_runtime(root / ".runtime", release, offline_archive=archive)
            with (patch.object(install, "__file__", str(root / "install.py")),
                  patch.object(install, "load_runtime_release", return_value=release),
                  patch.object(install, "urlopen") as lookup):
                self.assertEqual(install.main(), 0)
            lookup.assert_not_called()

    def test_failed_approved_download_can_recover_from_an_older_approved_archive(self):
        package = self.bundle()
        bundled = dict(self.release(package), abi=2)
        newer = self.bundle("assets/qwen3vl-act-scales.safetensors")
        latest = dict(self.release(newer), version="v0.5.1", abi=4, older=[bundled])
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            (root / bundled["name"]).write_bytes(package)
            verify = unittest.mock.Mock(return_value=2)
            with (patch.object(install, "load_runtime_release", return_value=latest),
                  patch.object(install, "urlopen", side_effect=OSError("download unavailable"))):
                selected = install.update_runtime(root, allow_offline_recovery=True, verify=verify)
            self.assertEqual(selected, install.runtime_directory(root / ".runtime", bundled))
            self.assertEqual(install.runtime_selection(root / ".runtime")["active"], bundled["version"])

    def test_extraction_reports_progress_inside_a_single_large_file(self):
        for name, content in (("tela.zip", self.bundle()), ("tela.tar.gz", self.linux_bundle())):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                root = pathlib.Path(folder)
                archive = root / name
                archive.write_bytes(content)
                events = []
                with patch.object(install, "CHUNK_SIZE", 3):
                    install.extract_archive(archive, root / "runtime", on_progress=events.append)
                self.assertGreater(len(events), 2)
                self.assertEqual(events[-1]["phase"], "extract")
                self.assertGreater(events[0]["received"], 0)
                self.assertEqual(events[-1]["received"], events[-1]["total"])

    def test_win32_uses_its_approved_archives(self):
        with patch.object(sys, "platform", "win32"), patch("platform.machine", return_value="AMD64"):
            release = install.load_runtime_release(pathlib.Path(install.__file__).parent)
        self.assertEqual((release["version"], release["abi"], release["name"]),
                         ("v0.5.26", 5, "tela-windows-x86_64.zip"))
        self.assertEqual([(item["version"], item["abi"]) for item in release["older"] if item["name"] == release["name"]],
                         [("v0.5.25", 5), ("v0.5.24", 5), ("v0.5.23", 5), ("v0.5.22", 5), ("v0.5.21", 5), ("v0.5.20", 5), ("v0.5.19", 5), ("v0.5.18", 5), ("v0.5.16", 5), ("v0.5.8", 5), ("v0.5.1", 4), ("v0.4.8", 2)])
        alternative, = [item for item in release["older"] if item.get("cuda") == "cu134" and item["version"] == release["version"]]
        self.assertEqual((alternative["version"], alternative["abi"], alternative["name"]),
                         ("v0.5.26", 5, "tela-windows-x86_64-cu134.zip"))

    def test_unified_library_layout_does_not_weaken_legacy_checks(self):
        for platform, old, new in (("linux", "lib/libh3.so", "lib/libtela.so"),
                                   ("win32", "bin/h3.dll", "bin/tela.dll")):
            with self.subTest(platform=platform), patch.object(sys, "platform", platform), patch("platform.machine", return_value="AMD64"):
                bundled = install.load_runtime_release(pathlib.Path(install.__file__).parent)
                for release in install.approved_runtime_releases(bundled):
                    version = tuple(map(int, release["version"][1:].split(".")))
                    if version < (0, 5, 19):
                        continue
                    files = install.required_runtime_files(release)
                    if version >= (0, 5, 20):
                        self.assertIn(new, files)
                        self.assertNotIn(old, files)
                        self.assertEqual(install.runtime_library_path(release), new)
                    else:
                        self.assertIn(old, files)
                        self.assertEqual(install.runtime_library_path(release), old)

    def test_switches_and_rolls_back_between_builds_of_the_same_version(self):
        primary_archive = self.bundle()
        primary = dict(self.release(primary_archive), abi=2)
        archive = self.bundle("bin/cudart64_13.dll", "bin/cublasLt64_13.dll")
        alternate = dict(self.release(archive), abi=2, cuda="cu134", name="tela-cu134.zip")
        catalog = dict(primary, older=[alternate])
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            runtime = root / ".runtime"
            offline = root / primary["name"]
            offline.write_bytes(primary_archive)
            old = install.install_runtime(runtime, primary, offline_archive=offline)
            alternate_archive = root / alternate["name"]
            alternate_archive.write_bytes(archive)
            with (patch.object(install, "load_runtime_release", return_value=catalog),
                  patch.object(install, "detect_cuda_driver_version", return_value=12080) as driver,
                  patch.object(install, "urlopen") as download):
                verify = unittest.mock.Mock(return_value=2)
                with self.assertRaisesRegex(RuntimeError, "CUDA 13.0"):
                    install.update_runtime(root, build="cu134", verify=verify)
                download.assert_not_called()
                verify.assert_not_called()
                self.assertEqual(install.managed_runtime(runtime, catalog)[0], old)
                driver.return_value = 13000
                verify.side_effect = RuntimeError("CUDA self-check failed")
                with self.assertRaisesRegex(RuntimeError, "CUDA self-check failed"):
                    install.update_runtime(root, build="cu134", verify=verify)
                self.assertEqual(install.managed_runtime(runtime, catalog)[0], old)
                self.assertTrue(alternate_archive.is_file())
                verify.side_effect = None
                new = install.update_runtime(root, build="cu134", verify=verify)
                self.assertNotEqual(new, old)
                self.assertFalse(alternate_archive.exists())
                self.assertEqual(install.update_runtime(root, verify=verify), new)
                self.assertEqual(install.rollback_runtime(root), old)
                self.assertEqual(install.rollback_runtime(root), new)

    def test_catalog_has_distinct_runtime_paths_and_keys(self):
        for platform in ("linux", "win32"):
            with self.subTest(platform=platform), patch.object(sys, "platform", platform):
                root = pathlib.Path(install.__file__).parent
                releases = install.approved_runtime_releases(install.runtime_catalog(root))
                paths = {install.runtime_directory(root, r) for r in releases}
                self.assertEqual(len(paths), len(releases))
                self.assertEqual(len({install.runtime_key(r) for r in releases}), len(releases))
                for release in releases:
                    self.assertIn(release["version"], install.runtime_directory(root, release).name)

    def test_catalog_rejects_directory_collision(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "platform", "linux"):
            root = pathlib.Path(tmp)
            releases = [{"version": version, "directory": "same"} for version in ("v0.5.22", "v0.5.20")]
            (root / "runtime_release.json").write_text(json.dumps({"linux": releases}))
            with self.assertRaisesRegex(RuntimeError, "duplicate"):
                install.runtime_catalog(root)

    def test_linux_0194_recovery_and_switching(self):
        cli, lib = b"test-0.5.22", b"test-library"
        signature = (len(cli), hashlib.sha256(cli).hexdigest(), hashlib.sha256(lib).hexdigest())
        with (patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"),
              patch.dict(install.os.environ, {"TELA_EXECUTABLE": "", "TELA_HOME": ""}),
              patch.object(install, "_LINUX_0522_FILES", dict.fromkeys(("cu128", "cu134"), signature))):
            for build in ("cu128", "cu134"):
                for case in ("record", "offline", "duplicate", "external", "conflict", "old", "wrong_lib",
                             "unreadable", "stale_selection"):
                    with self.subTest(build=build, case=case), tempfile.TemporaryDirectory() as tmp:
                        root = pathlib.Path(tmp).resolve()
                        shutil.copy(pathlib.Path(install.__file__).with_name("runtime_release.json"), root)
                        catalog = install.load_runtime_release(root)
                        versions = {r["version"]: r for r in install.approved_runtime_releases(catalog)
                                    if install.runtime_build(r) == build}
                        old, new = versions["v0.5.20"], versions["v0.5.22"]
                        rt = root / ".runtime"
                        src, dst = (install.runtime_directory(rt, r) for r in (old, new))
                        for name in install.required_runtime_files(old):
                            (src / name).parent.mkdir(parents=True, exist_ok=True)
                            (src / name).touch()
                        (src / "bin/tela").write_bytes(b"test-0.5.20" if case == "old" else cli)
                        (src / "lib/libtela.so").write_bytes(b"other" if case == "wrong_lib" else lib)
                        if case == "record":
                            data = dict(new, directory=src.name)
                            (src / install.INSTALLED_RELEASE).write_text(json.dumps(data))
                            install.activate_runtime(rt, install.runtime_key(new))
                        if case == "duplicate":
                            shutil.copytree(src, dst)
                        if case == "external":
                            (rt / install.MANUAL_RUNTIME).write_text("{}")
                        if case == "conflict":
                            (src / install.INSTALLED_RELEASE).write_text(json.dumps(old))
                        if case == "unreadable":
                            with patch.object(install, "_matches_linux_0522", side_effect=PermissionError("denied")):
                                install.repair_linux_layout(root, catalog)
                                self.assertEqual(install.installed_runtimes(rt, catalog), {})
                                self.assertTrue(src.is_dir())
                                self.assertFalse(dst.exists())
                            continue
                        if case == "stale_selection":
                            install.activate_runtime(rt, install.runtime_key(old), install.runtime_key(new))
                        for _ in range(2):
                            install.repair_linux_layout(root, catalog)
                        if case in ("old", "wrong_lib"):
                            self.assertTrue(src.is_dir())
                            self.assertFalse(dst.exists())
                            self.assertEqual(list(install.installed_runtimes(rt, catalog)), [install.runtime_key(old)])
                            continue
                        if case == "stale_selection":
                            self.assertEqual(install.runtime_selection(rt)["active"], install.runtime_key(new))
                        moved = case in ("record", "offline", "stale_selection")
                        self.assertEqual(src.exists(), not moved)
                        path = dst if moved or case == "duplicate" else src
                        self.assertEqual((path / "bin/tela").read_bytes(), cli)
                        installed = install.installed_runtimes(rt, catalog)
                        self.assertEqual(list(installed), [install.runtime_key(new)])
                        self.assertEqual(install.managed_runtime(rt, catalog)[0], path)
                        with self.assertRaisesRegex(RuntimeError, "No previous"):
                            install.rollback_runtime(root)
                        if not moved:
                            with self.assertRaisesRegex(RuntimeError, "Cannot install"):
                                install.install_runtime(rt, old)

    def test_linux_uses_its_approved_archives(self):
        with patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"):
            release = install.load_runtime_release(pathlib.Path(install.__file__).parent)
        self.assertEqual((release["version"], release["abi"], release["name"]),
                         ("v0.5.26", 5, "tela-linux-x86_64.tar.gz"))
        self.assertEqual([(item["version"], item["abi"]) for item in release["older"] if item["name"] == release["name"]],
                         [("v0.5.25", 5), ("v0.5.24", 5), ("v0.5.23", 5), ("v0.5.22", 5), ("v0.5.21", 5), ("v0.5.20", 5), ("v0.5.19", 5), ("v0.5.18", 5), ("v0.5.8", 5), ("v0.5.1", 4), ("v0.4.8", 2)])
        alternative, = [item for item in release["older"] if item.get("cuda") == "cu134" and item["version"] == release["version"]]
        self.assertEqual((alternative["version"], alternative["abi"], alternative["name"]),
                         ("v0.5.26", 5, "tela-linux-x86_64-cu134.tar.gz"))
        self.assertNotEqual(release["directory"], alternative["directory"])

    def test_update_fetches_only_the_approved_archive_url(self):
        package = self.bundle()
        release = dict(self.release(package), abi=2)
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            with (patch.object(install, "load_runtime_release", return_value=release),
                  patch.object(install, "urlopen", return_value=io.BytesIO(package)) as request):
                install.update_runtime(root, verify=unittest.mock.Mock(return_value=2))
            request.assert_called_once_with(release["url"], timeout=60)

    def test_verification_failure_keeps_installed_runtime_and_offline_archive(self):
        data = self.bundle()
        release = self.release(data)
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            archive = root / release["name"]
            archive.write_bytes(data)
            runtime = root / ".runtime"
            existing = install.runtime_directory(runtime, {"version": "v0.4.7"})
            existing.mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "unsupported ABI"):
                install.install_runtime(runtime, release, offline_archive=archive, offline_only=True,
                                        verify=unittest.mock.Mock(side_effect=RuntimeError("unsupported ABI")))
            self.assertFalse(install.runtime_directory(runtime, release).exists())
            self.assertTrue(existing.is_dir())
            self.assertEqual(archive.read_bytes(), data)

    def test_verified_newer_runtime_becomes_the_managed_runtime(self):
        bundled = dict(self.release(self.bundle()), abi=2)
        package = self.bundle("assets/qwen3vl-act-scales.safetensors")
        candidate = dict(self.release(package), version="v0.5.10", abi=4, older=[bundled])
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            runtime = root / ".runtime"
            archive = root / candidate["name"]
            archive.write_bytes(package)
            with (patch.object(install, "load_runtime_release", return_value=candidate),
                  patch.object(install, "urlopen") as request):
                destination = install.update_runtime(root, verify=unittest.mock.Mock(return_value=4))
            self.assertEqual(destination, install.runtime_directory(runtime, candidate))
            self.assertFalse(archive.exists())
            request.assert_not_called()
            selected, release = install.managed_runtime(runtime, candidate)
            self.assertEqual((selected, release["version"], release["abi"]), (destination, "v0.5.10", 4))

    def test_unknown_installed_version_and_saved_selection_are_ignored(self):
        bundled = dict(self.release(self.bundle()), abi=2)
        newer = dict(self.release(self.bundle("assets/qwen3vl-act-scales.safetensors")), version="v0.5.10", abi=4)
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            runtime = install.runtime_directory(root / ".runtime", newer)
            for name in install.required_runtime_files(newer):
                file = runtime / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            (runtime / install.INSTALLED_RELEASE).write_text(json.dumps(newer), encoding="utf-8")
            runtime_root = root / ".runtime"
            install.activate_runtime(runtime_root, newer["version"])
            self.assertIsNone(install.managed_runtime(runtime_root, bundled))
            self.assertTrue(runtime.is_dir())

    def linux_bundle(self, *extras):
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w:gz") as archive:
            for name in install.REQUIRED_LINUX_FILES:
                entry = tarfile.TarInfo(name)
                entry.mode = 0o755 if name == "bin/tela" else 0o644
                entry.size = 7
                archive.addfile(entry, io.BytesIO(b"fixture"))
            for extra in extras:
                archive.addfile(extra)
        return data.getvalue()

    def test_linux_startup_extracts_official_layout_offline(self):
        data = self.linux_bundle()
        with tempfile.TemporaryDirectory() as folder, patch("urllib.request.urlopen") as request:
            plugin = pathlib.Path(folder)
            linux = {**self.release(data), "name": "tela-linux-x86_64.tar.gz", "directory": "tela-v0.4.8-linux-x86_64"}
            script = self.startup_script(plugin, linux, platform_name="linux")
            (plugin / linux["name"]).write_bytes(data)
            with patch.object(sys, "platform", "linux"), patch("platform.machine", return_value="x86_64"):
                runpy.run_path(str(script))
            root = plugin / ".runtime" / linux["directory"]
            self.assertTrue((root / "bin/tela").is_file())
            self.assertTrue((root / "lib/libh3.so").is_file())
            if sys.platform != "win32":
                self.assertTrue((root / "bin/tela").stat().st_mode & 0o111)
            request.assert_not_called()

    def test_linux_tar_rejects_paths_outside_runtime(self):
        entry = tarfile.TarInfo("../outside")
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            archive = root / "tela-linux-x86_64.tar.gz"
            archive.write_bytes(self.linux_bundle(entry))
            with self.assertRaisesRegex(RuntimeError, "Invalid Tela archive entry"):
                install.extract_archive(archive, root / "runtime")
            self.assertFalse((root / "outside").exists())

    @unittest.skipUnless(sys.platform == "linux", "requires real Linux symlinks")
    def test_linux_tar_extracts_relative_symlink_chains_out_of_order(self):
        links = []
        for name, destination in (
            ("bin/tela-library.so", "../lib/libtela.so"),
            ("lib/libtela.so", "libtela.so.2"),
            ("lib/libtela.so.2", "libh3.so"),
        ):
            entry = tarfile.TarInfo(name)
            entry.type, entry.linkname = tarfile.SYMTYPE, destination
            links.append(entry)
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            archive = root / "tela-linux-x86_64.tar.gz"
            archive.write_bytes(self.linux_bundle(*links))
            target = root / "runtime"
            install.extract_archive(archive, target)
            link = target / links[0].name
            self.assertEqual(link.readlink().as_posix(), links[0].linkname)
            self.assertEqual(link.read_bytes(), b"fixture")

    def test_linux_tar_rejects_outside_and_circular_symlinks(self):
        for destination in ("../../outside.so", "libalias.so"):
            with self.subTest(destination=destination), tempfile.TemporaryDirectory() as folder:
                root = pathlib.Path(folder)
                entry = tarfile.TarInfo("lib/libalias.so")
                entry.type, entry.linkname = tarfile.SYMTYPE, destination
                archive = root / "tela-linux-x86_64.tar.gz"
                archive.write_bytes(self.linux_bundle(entry))
                target = root / "runtime"
                with self.assertRaisesRegex(RuntimeError, "Invalid Tela archive entry"):
                    install.extract_archive(archive, target)
                self.assertFalse((target / entry.name).is_symlink())

    def bundle(self, *extras):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            for file in (*install.REQUIRED_WINDOWS_FILES, "bin/h3.dll"):
                archive.writestr(file, "fixture")
            for extra in extras:
                archive.writestr(extra, "outside")
        return data.getvalue()

    def release(self, data):
        return dict(version="v0.4.8", name="tela-windows-x86_64.zip",
                    url="https://example.test/tela.zip", sha256=hashlib.sha256(data).hexdigest())

    def startup_script(self, plugin, release, *, platform_name="win32"):
        source = pathlib.Path(install.__file__).parent
        for name in ("install.py", "prestartup_script.py"):
            shutil.copyfile(source / name, plugin / name)
        (plugin / "runtime_release.json").write_text(json.dumps({platform_name: [release]}), encoding="utf-8")
        return plugin / "prestartup_script.py"

    def test_startup_installs_plugin_root_backup_without_network(self):
        data = self.bundle()
        with tempfile.TemporaryDirectory() as folder, patch("urllib.request.urlopen") as request:
            plugin = pathlib.Path(folder)
            release = self.release(data)
            script = self.startup_script(plugin, release)
            archive = plugin / release["name"]
            archive.write_bytes(data)
            with patch.object(sys, "platform", "win32"), patch("platform.machine", return_value="AMD64"):
                runpy.run_path(str(script))
            target = plugin / ".runtime" / ("tela-" + release["version"])
            self.assertTrue(install.is_complete(target))
            self.assertFalse(archive.exists())
            request.assert_not_called()

    def test_startup_without_backup_leaves_online_install_to_manager(self):
        with tempfile.TemporaryDirectory() as folder, patch("urllib.request.urlopen") as request:
            plugin = pathlib.Path(folder)
            script = self.startup_script(plugin, self.release(self.bundle()))
            with patch.object(sys, "platform", "win32"), patch("platform.machine", return_value="AMD64"):
                runpy.run_path(str(script))
            self.assertFalse((plugin / ".runtime").exists())
            request.assert_not_called()

    def test_startup_keeps_archive_pending_official_verification(self):
        with tempfile.TemporaryDirectory() as folder, patch("urllib.request.urlopen") as request:
            plugin = pathlib.Path(folder)
            release = self.release(self.bundle())
            script = self.startup_script(plugin, release)
            archive = plugin / release["name"]
            archive.write_bytes(b"unknown offline ZIP")
            message = io.StringIO()
            errors = io.StringIO()
            with (patch.object(sys, "platform", "win32"), patch("platform.machine", return_value="AMD64"),
                  redirect_stdout(message), redirect_stderr(errors)):
                runpy.run_path(str(script))
            self.assertIn("not in this plugin's approved releases", message.getvalue())
            self.assertEqual(errors.getvalue(), "")
            self.assertEqual(archive.read_bytes(), b"unknown offline ZIP")
            request.assert_not_called()

    def test_fresh_install_downloads_and_repeat_reuses(self):
        data = self.bundle()
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen", return_value=io.BytesIO(data)) as request:
            path = pathlib.Path(folder)
            release = self.release(data)
            target = install.install_runtime(path, release)
            self.assertTrue((target / "bin" / "h3.dll").is_file())
            self.assertEqual(install.install_runtime(path, release), target)
            request.assert_called_once()

    def test_verified_cached_archive_is_reused_offline(self):
        data = self.bundle()
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen") as request:
            path = pathlib.Path(folder)
            release = self.release(data)
            (path / release["name"]).write_bytes(data)
            self.assertTrue(install.install_runtime(path, release).is_dir())
            request.assert_not_called()

    def test_plugin_root_zip_is_preferred_even_with_an_abandoned_partial_download(self):
        data = self.bundle()
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen") as request:
            plugin = pathlib.Path(folder)
            release = self.release(data)
            offline = plugin / release["name"]
            offline.write_bytes(data)
            runtime = plugin / ".runtime"
            abandoned = runtime / "install-abandoned" / release["name"]
            abandoned.parent.mkdir(parents=True)
            abandoned.write_bytes(b"incomplete download")
            target = install.install_runtime(runtime, release, offline_archive=offline)
            self.assertTrue((target / "bin" / "tela.exe").is_file())
            self.assertTrue(abandoned.is_file())
            request.assert_not_called()

    def test_invalid_plugin_root_zip_reports_checksum_without_starting_download(self):
        data = self.bundle()
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen") as request:
            plugin = pathlib.Path(folder)
            release = self.release(data)
            offline = plugin / release["name"]
            offline.write_bytes(b"wrong version or incomplete")
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                install.install_runtime(plugin / ".runtime", release, offline_archive=offline)
            request.assert_not_called()

    def test_checksum_failure_leaves_no_runtime(self):
        data = self.bundle()
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen", return_value=io.BytesIO(b"corrupt")):
            path = pathlib.Path(folder)
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                install.install_runtime(path, self.release(data))
            self.assertEqual(list(path.iterdir()), [])

    def test_unsafe_member_is_rejected_before_install(self):
        data = self.bundle("../outside.exe")
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen", return_value=io.BytesIO(data)):
            path = pathlib.Path(folder)
            with self.assertRaisesRegex(RuntimeError, "archive entry"):
                install.install_runtime(path, self.release(data))
            self.assertEqual(list(path.iterdir()), [])

    def test_incomplete_existing_destination_is_replaced_cleanly(self):
        data = self.bundle()
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen", return_value=io.BytesIO(data)):
            path = pathlib.Path(folder)
            release = self.release(data)
            broken = path / f"tela-{release['version']}" / "bin"
            broken.mkdir(parents=True)
            (broken / "orphan.dll").write_bytes(b"leftover")
            target = install.install_runtime(path, release)
            self.assertTrue(install.is_complete(target))
            self.assertFalse((target / "bin" / "orphan.dll").exists())

    def test_downloaded_archive_is_removed_after_successful_installation(self):
        data = self.bundle()
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen", return_value=io.BytesIO(data)):
            path = pathlib.Path(folder)
            release = self.release(data)
            install.install_runtime(path, release)
            self.assertFalse((path / release["name"]).exists())

    def test_online_upgrade_preserves_unused_root_archive_but_cleans_known_cache(self):
        older = self.bundle()
        newer = self.bundle("assets/qwen3vl-act-scales.safetensors")
        old_release = self.release(older)
        release = dict(self.release(newer), version="v0.5.1", abi=4, older=[old_release])
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen", return_value=io.BytesIO(newer)):
            root = pathlib.Path(folder)
            manual = root / release["name"]
            manual.write_bytes(older)
            runtime = root / ".runtime"
            runtime.mkdir()
            cached = runtime / release["name"]
            cached.write_bytes(older)
            destination = install.install_runtime(runtime, release, offline_archive=manual)
            self.assertTrue((destination / "assets/qwen3vl-act-scales.safetensors").is_file())
            self.assertEqual(manual.read_bytes(), older)
            self.assertFalse(cached.exists())

    def test_unapproved_newer_archive_is_preserved_offline(self):
        older = self.bundle()
        newer = self.bundle("assets/qwen3vl-act-scales.safetensors")
        candidate = dict(self.release(newer), version="v0.5.1", abi=4)
        release = dict(self.release(older), abi=2)
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen") as request:
            root = pathlib.Path(folder)
            archive = root / release["name"]
            archive.write_bytes(newer)
            runtime = root / ".runtime"
            with redirect_stdout(io.StringIO()) as output:
                self.assertIsNone(install.install_runtime(runtime, release, offline_archive=archive, offline_only=True))
            self.assertEqual(archive.read_bytes(), newer)
            self.assertFalse(install.runtime_directory(runtime, candidate).exists())
            self.assertIn("approved releases", output.getvalue())
            request.assert_not_called()

    def test_offline_abi2_archive_can_restore_legacy_runtime_when_abi4_is_default(self):
        older = self.bundle()
        newer = self.bundle("assets/qwen3vl-act-scales.safetensors")
        legacy = dict(self.release(older), abi=2)
        release = dict(self.release(newer), version="v0.5.1", abi=4, older=[legacy])
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "urlopen") as request:
            root = pathlib.Path(folder)
            archive = root / release["name"]
            archive.write_bytes(older)
            runtime = root / ".runtime"
            destination = install.install_runtime(runtime, release, offline_archive=archive, offline_only=True)
            self.assertEqual(destination, install.runtime_directory(runtime, legacy))
            self.assertTrue(install.is_complete(destination))
            self.assertFalse(archive.exists())
            request.assert_not_called()

    def test_archive_locked_after_extraction_leaves_a_usable_runtime(self):
        data = self.bundle()
        release = self.release(data)
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()) as stderr:
            root = pathlib.Path(folder)
            manual = root / release["name"]
            manual.write_bytes(data)
            original = pathlib.Path.unlink

            def unlink(path, *args, **kwargs):
                if path == manual:
                    raise PermissionError("WinError 32")
                return original(path, *args, **kwargs)

            with patch.object(pathlib.Path, "unlink", unlink):
                destination = install.install_runtime(root / ".runtime", release, offline_archive=manual, offline_only=True)
            self.assertTrue(install.is_complete(destination))
            self.assertTrue(manual.is_file())
            self.assertIn(str(manual), stderr.getvalue())

    def test_windows_copy_fallback_installs_the_entire_verified_runtime(self):
        data = self.bundle("nested/extra.txt")
        release = self.release(data)
        denied = PermissionError("locked")
        denied.winerror = 32
        with tempfile.TemporaryDirectory() as folder, patch.object(install, "sleep"), \
             patch.object(pathlib.Path, "rename", side_effect=denied):
            root = pathlib.Path(folder)
            file = root / release["name"]
            file.write_bytes(data)
            events = []
            target = install.install_runtime(root / ".runtime", release, offline_archive=file,
                                             verify=lambda *_: 2, on_progress=events.append)
            self.assertTrue(install.is_complete(target))
            self.assertEqual((target / "nested/extra.txt").read_bytes(), b"outside")
            self.assertTrue((target / install.INSTALLED_RELEASE).is_file())
            self.assertFalse((target / install.COPY_PENDING).exists())
            self.assertIn("publish_copy", [e["phase"] for e in events])
            self.assertFalse(file.exists())

    def test_copy_failure_keeps_active_selection_and_offline_package(self):
        data = self.bundle()
        release = self.release(data)
        denied = PermissionError("denied")
        denied.winerror = 5
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            runtime = root / ".runtime"
            install.activate_runtime(runtime, "v0.4.7", "v0.4.6")
            old = install.runtime_selection(runtime)
            file = root / release["name"]
            file.write_bytes(data)
            target = install.runtime_directory(runtime, release)
            real_hash = install.archive_sha256

            def corrupt(path):
                if path.is_relative_to(target):
                    self.assertFalse(install.is_complete(target, (path.relative_to(target),)))
                    return "bad"
                return real_hash(path)

            with (patch.object(install, "load_runtime_release", return_value=release),
                  patch.object(install, "detect_cuda_driver_version", return_value=None),
                  patch.object(pathlib.Path, "rename", side_effect=denied),
                  patch.object(install, "sleep"), patch.object(install, "archive_sha256", side_effect=corrupt),
                  self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch after copying")):
                install.update_runtime(root, verify=lambda *_: 2)
            self.assertEqual(old, install.runtime_selection(runtime))
            self.assertFalse(target.exists())
            self.assertEqual(file.read_bytes(), data)

    def test_copy_never_merges_with_existing_directory_or_retries_unrelated_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            stage = pathlib.Path(folder) / "stage"
            stage.mkdir()
            target = stage.with_name("target")
            target.mkdir()
            existing = target / "local.txt"
            existing.write_bytes(b"custom")
            with self.assertRaises(FileExistsError):
                install.copy_verified_directory(stage, target)
            self.assertEqual(existing.read_bytes(), b"custom")
            with patch.object(pathlib.Path, "rename", side_effect=OSError("other")) as move, \
                 self.assertRaisesRegex(OSError, "other"):
                install.publish_directory(stage, target.with_name("other"))
            move.assert_called_once()

    def test_install_retries_temporary_windows_directory_lock(self):
        data = self.bundle()
        release = self.release(data)
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            archive = root / release["name"]
            archive.write_bytes(data)
            runtime = root / ".runtime"
            rename = pathlib.Path.rename
            attempts = []

            def locked_once(path, destination):
                attempts.append(path)
                if len(attempts) == 1:
                    error = PermissionError("staging directory still in use")
                    error.winerror = 5
                    raise error
                return rename(path, destination)

            with patch.object(pathlib.Path, "rename", locked_once):
                destination = install.install_runtime(runtime, release, offline_archive=archive, offline_only=True)
            self.assertEqual(len(attempts), 2)
            self.assertTrue(install.is_complete(destination))
            self.assertFalse(archive.exists())


if __name__ == "__main__":
    unittest.main()
