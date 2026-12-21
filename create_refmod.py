"""Create native Tela RefMods and hand them to Ref2VA without a model-list refresh."""
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace

import folder_paths
import torch
from comfy import model_management
from comfy_api.latest import io, ui

from .backend import (allocate_comfy_task_directory, find_executable, prepare_vram_for_subprocess,
                      run_output_process, tela_subprocess_env, temporary_inputs)
from .cli_media import pictures_input, video_source, write_pictures
from .nodes import TelaRuntimeNode, ordered_reference_pictures, save_audio_reference
from .refmod_options import RefMod
from .sampler_node import SELECT_VAE
from .sampler_v2 import CATEGORY, TelaOptions


def file_stem(filename):
    name = filename.strip()
    if name.lower().endswith(".safetensors"):
        name = name[:-len(".safetensors")].strip()
    if (not name or name.startswith(".") or name.endswith(".")
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)
            or (os.name == "nt" and Path(name).is_reserved())):
        raise ValueError("Enter a RefMod filename without folders or reserved characters.")
    return name


def publish_refmod(source, stem):
    # Stage on the destination volume even when ComfyUI temp is on a different drive.
    root = Path(folder_paths.models_dir) / "refmods"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".creating-") as staging:
        ready = Path(staging) / "ready.tmp"
        shutil.copyfile(source, ready)
        index = 0
        while True:
            suffix = f"_{index:03d}" if index else ""
            target = root / f"{stem}{suffix}.safetensors"
            try:
                # Neither operation replaces an existing file, even across concurrent jobs.
                if os.name == "nt":
                    ready.rename(target)
                else:
                    os.link(ready, target)
                return target.resolve()
            except FileExistsError:
                index += 1


def vae_path(selection, label):
    if not selection or selection == SELECT_VAE:
        raise ValueError(f"Select the H3 {label} VAE for the connected reference.")
    return str(Path(folder_paths.get_full_path_or_raise("vae", selection)).resolve())


class TelaCreateRefMod(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        vaes = [SELECT_VAE, *folder_paths.get_filename_list("vae")]
        return io.Schema(
            node_id="MieTelaCreateRefMod", display_name="Tela Create RefMod 🐑", category=CATEGORY,
            description="Save an H3 reference in models/refmods and optionally connect options to Ref2VA.",
            is_output_node=True,
            inputs=[
                pictures_input(),
                io.MultiType.Input("reference_video", types=[io.Video, io.Image], optional=True,
                                   tooltip="Visual reference only. IMAGE batches play at 24 fps. Connect sound separately."),
                io.Audio.Input("reference_audio", optional=True, tooltip="Voice or sound reference."),
                TelaOptions.Input("options", optional=True, tooltip="Append this reference to existing Tela options."),
                io.Combo.Input("video_vae", options=vaes, default=SELECT_VAE, display_name="Video VAE",
                               tooltip="Required for images and video."),
                io.Combo.Input("audio_vae", options=vaes, default=SELECT_VAE, display_name="Audio VAE",
                               tooltip="Required for audio."),
                io.Float.Input("retention", default=1.0, min=0., max=1., step=.01,
                               tooltip="Stored reference detail. 1 preserves full detail. 0 disables this reference."),
                io.String.Input("filename", default="my-refmod", dynamic_prompts=False,
                                tooltip="Saved under models/refmods. Existing names get a numbered suffix."),
                io.Float.Input("megapixels", default=1., min=.01, max=64., step=.01, advanced=True,
                               tooltip="Target megapixels per image or video frame, keeping the source aspect ratio."),
                io.Float.Input("max_seconds", display_name="Max Audio Seconds", default=30., min=.01,
                               max=3600., step=.1, advanced=True),
                io.Int.Input("max_frames", display_name="Max Video Frames", default=0, min=0, advanced=True,
                             tooltip="0 uses Tela's default video length."),
            ],
            outputs=[TelaOptions.Output("options"), io.String.Output("filename")],
        )

    @classmethod
    def execute(cls, filename, video_vae=SELECT_VAE, audio_vae=SELECT_VAE, retention=1., megapixels=1.,
                max_seconds=30., max_frames=0, reference_images=None, reference_video=None,
                reference_audio=None, options=None):
        stem = file_stem(filename)
        visual = bool(ordered_reference_pictures(reference_images)) or reference_video is not None
        if not visual and reference_audio is None:
            raise ValueError("Connect at least one image, video or audio to Tela Create RefMod.")
        if not 0 <= retention <= 1:
            raise ValueError("RefMod retention must be between 0 and 1.")
        args = ["refmod", "--name", stem, "--retention", str(retention)]
        if visual:
            if not math.isfinite(megapixels) or megapixels <= 0:
                raise ValueError("RefMod megapixels must be positive.")
            args.extend(["--video-vae", vae_path(video_vae, "Video")])
        if reference_video is not None:
            if type(max_frames) is not int or max_frames < 0:
                raise ValueError("Max Video Frames must be a non-negative integer.")
            args.extend(["--frames", str(max_frames)])
        if reference_audio is not None:
            if not math.isfinite(max_seconds) or max_seconds <= 0:
                raise ValueError("Max Audio Seconds must be positive.")
            args.extend(["--audio-vae", vae_path(audio_vae, "Audio"), "--max-seconds", str(max_seconds)])

        exe = find_executable()
        task = allocate_comfy_task_directory("mie-tela-refmod-")
        with temporary_inputs("inputs-", parent=task) as work:
            for image in write_pictures(reference_images, work):
                args.extend(["--ref", f"{image}:{megapixels:g}mp"])
            if reference_video is not None:
                if isinstance(reference_video, torch.Tensor):
                    from .cli_media import _components_to_file
                    path = work / "video.mkv"
                    _components_to_file(SimpleNamespace(images=reference_video, frame_rate=24, audio=None), path)
                else:
                    path = video_source(reference_video, work)
                args.extend(["--ref", f"{path}:{megapixels:g}mp"])
            if reference_audio is not None:
                args.extend(["--ref", str(save_audio_reference(reference_audio, work / "audio.wav"))])
            output = task / "result.safetensors"
            prepare_vram_for_subprocess(model_management)
            try:
                run_output_process([str(exe), *args, "-o", "./result.safetensors"], output,
                                   model_management.throw_exception_if_processing_interrupted,
                                   "RefMod", cwd=task, env=tela_subprocess_env(exe))
                model_management.throw_exception_if_processing_interrupted()
                saved = publish_refmod(output, stem)
            finally:
                output.unlink(missing_ok=True)
        settings = dict(options or {})
        settings["refmod_entries"] = (*settings.get("refmod_entries", ()), RefMod(saved, 1., 1))
        logging.info("[Mie-Tela] Saved RefMod: %s", saved)
        return io.NodeOutput(settings, saved.name, ui=ui.PreviewText(f"Saved models/refmods/{saved.name}"))
