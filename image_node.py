"""Tela image node — MiniMax-H3-Image still generation.

Renders a single still with the external Sfumato Tela runtime and returns it as a
native ComfyUI IMAGE tensor, so the result can feed any downstream image node.

Stills use the CLI by default. Live preview uses the worker's native step
callback and writes the final Image VAE output to the same PNG handoff.
"""

import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image
from comfy import model_management
from comfy_api.latest import io
import folder_paths

from .backend import (
    MAX_REFERENCE_IMAGES,
    allocate_comfy_task_directory, find_executable, find_h3_library, make_comfy_progress_callback,
    prepare_vram_for_subprocess, runtime_root, spectral_wire_options,
    run_output_process, tela_subprocess_env, temporary_inputs,
)
from .lora_modes import lora_arguments
from .nodes import TelaLoRAStack, TelaRuntimeNode, ordered_reference_pictures, save_reference
from .sampler_node import SELECT_ENCODER, SELECT_VAE


MISSING_IMAGE_CHECKPOINT = "(add a MiniMax H3 Image checkpoint)"


def image_checkpoint_names() -> list[str]:
    """Checkpoints that can plausibly drive H3-Image.

    Tela loads whatever `--checkpoint` points at, so every diffusion_models entry is
    offered; the ones whose name mentions image are listed first for convenience.
    """
    names = folder_paths.get_filename_list("diffusion_models") or []
    if not names:
        return [MISSING_IMAGE_CHECKPOINT]
    preferred = [name for name in names if "image" in Path(name).name.lower()]
    rest = [name for name in names if name not in preferred]
    return preferred + rest


def image_options(*, checkpoint, text_encoder, image_vae, steps, sampler, vram_budget,
                  extra_loras=(), video_vae=None, plato_key=None):
    # Keep explicit LoRA order and omit steps=0 to use the checkpoint schedule.
    options = [
        ("checkpoint", str(checkpoint)), ("text-encoder", str(text_encoder)),
        ("image-vae", str(image_vae)), ("sampler", sampler), ("audio", "none"),
        ("vram-budget", vram_budget), ("lora", "none"),
    ]
    if plato_key is not None:
        options.append(("plato-key", str(plato_key)))
    if steps:
        options.append(("steps", str(steps)))
    options.extend(("lora", spec) for spec in lora_arguments(checkpoint, extra_loras))
    if video_vae is not None:
        options.append(("video-vae", str(video_vae)))
    return options


def image_command(*, executable, prompt_file, output, width, height, seed,
                  reference_images=(), video_vae=None, runtime_args=(), **model) -> list[str]:
    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("Width and height must be positive multiples of 32.")
    options = image_options(**model, video_vae=video_vae if reference_images else None)
    return [
        str(executable), "render", *(v for k, val in options for v in ("--" + k, val)),
        "--prompt", f"@{prompt_file}", "--width", str(width), "--height", str(height),
        "--seed", str(seed), *([] if "--cfg" in runtime_args else ["--cfg", "1.0"]),
        "--preview", "off", *runtime_args, "-o", str(output),
        *(v for picture in reference_images for v in ("--ref", str(picture))),
    ]


def run_image_preview(executable, work, output, settings, pictures, prompt, width, height, seed, model):
    from .cli_media import runtime_values
    from .latent_node import prepare_live_preview
    from .latent_worker import PREVIEW_DEFAULTS

    if width <= 0 or height <= 0 or width % 32 or height % 32:
        raise ValueError("Width and height must be positive multiples of 32.")
    library = find_h3_library(executable)
    tokenizer = runtime_root(executable) / "assets" / "qwen2-tokenizer"
    if not (tokenizer / "vocab.json").is_file():
        raise FileNotFoundError("H3 Image live preview requires the bundled tokenizer.")
    values = runtime_values({**settings, "live_preview": False}, h3=True)
    cfg = float(values.pop("cfg", 1.0))
    negative = values.pop("prompt-neg", "")
    options = [*image_options(**model), ("tokenizer", str(tokenizer)), *values.items()]
    config = work / "image.json"
    progress_file = work / "progress.json"
    preview_file = work / "preview.json"
    preview_settings = {k: settings.get("preview_" + k, v) for k, v in PREVIEW_DEFAULTS.items()}
    preview_settings["frames"] = 1
    params, preview, media = prepare_live_preview(executable, preview_file, preview_settings)
    try:
        config.write_text(json.dumps({
            "library": str(library), "image_options": [f"{k}={v}" for k, v in options],
            "prompt": prompt, "negative_prompt": negative, "cfg": cfg,
            "width": width, "height": height, "frames": 1, "seed": seed,
            "references": [str(p) for p in pictures], "vram_budget": model["vram_budget"],
            "live_preview": preview, "progress_file": str(progress_file),
        }), encoding="utf-8")
        prepare_vram_for_subprocess(model_management)
        run_output_process(
            [sys.executable, str(Path(__file__).with_name("latent_worker.py")), str(config), str(output)],
            output, model_management.throw_exception_if_processing_interrupted, "a rendered still",
            env=tela_subprocess_env(executable, library=library), cwd=work,
            progress_file=progress_file, preview_file=preview_file if preview else None,
            on_progress=make_comfy_progress_callback(params["size"] != PREVIEW_DEFAULTS["size"]),
            on_media=media.show if media else None,
        )
    finally:
        if media is not None:
            media.close()


def load_still(path: Path) -> torch.Tensor:
    """Read a rendered PNG back as an IMAGE batch of one frame, [1, H, W, 3]."""
    with Image.open(path) as handle:
        rgb = handle.convert("RGB")
        pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0)


class TelaImage(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaImage",
            display_name="Tela Image 🐑",
            category="Mie/Tela",
            description=(
                "Generate an image or edit a reference with MiniMax-H3-Image. "
                "Connect the source as Picture 1 and describe what to change and keep. "
                "Needs an H3-Image checkpoint and the 2D Image VAE; returns a ComfyUI IMAGE."
            ),
            not_idempotent=True,
            inputs=[
                io.Combo.Input("checkpoint", options=image_checkpoint_names(),
                               tooltip="MiniMax-H3-Image diffusion model."),
                io.Combo.Input("text_encoder", options=[SELECT_ENCODER, *folder_paths.get_filename_list("text_encoders")],
                               default=SELECT_ENCODER,
                               tooltip="H3 Qwen3-VL 32B or, in V2, a smaller Qwen3-VL with a matching Plato Key."),
                io.Combo.Input("image_vae", options=[SELECT_VAE, *folder_paths.get_filename_list("vae")],
                               default=SELECT_VAE, display_name="Image VAE (H3)",
                               tooltip="Select a MiniMax H3 2D Image VAE from vae."),
                io.Combo.Input("video_vae", optional=True, display_name="Video VAE",
                               options=["auto", *folder_paths.get_filename_list("vae")], default="auto",
                               tooltip="Editing only. Choose a full H3 Video VAE (INT8 ConvRot or FP16) to encode "
                                       "the references. Auto uses Tela's search paths. Image VAE decodes the result. "
                                       "仅编辑图片时使用。选择完整的 H3 视频 VAE 编码参考图。auto 由 Tela 查找，"
                                       "文生图可留在 auto。图片 VAE 负责解码结果。"),
                io.String.Input("prompt", multiline=True),
                io.Int.Input("width", default=1024, min=32, max=8192, step=32, tooltip="Multiples of 32. 16 MP is 3552x4736."),
                io.Int.Input("height", default=1024, min=32, max=8192, step=32, tooltip="Multiples of 32. 16 MP is 3552x4736."),
                io.Int.Input("steps", default=0, min=0, max=100, display_name="Steps (0 = Auto)",
                             tooltip="0 lets Tela use the checkpoint's native schedule."),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF,
                             control_after_generate=True),
                io.String.Input("sampler", default="euler",
                               tooltip="Any Tela sampler: lcm, euler, piflow, res_2s, euler_ancestral, res_multistep, dpmpp_2m, dpmpp_2m_sde, er_sde, dpmpp_3m_sde."),
                io.String.Input("vram_budget", default="8gb",
                               tooltip="auto, or a hard cap such as 6gb / 8gb / 12gb / 16gb / 7230mb, up to 1024 GiB."),
                io.Autogrow.Input("reference_images", optional=True,
                                  display_name="Reference Pictures",
                                  template=io.Autogrow.TemplatePrefix(
                                      input=io.Image.Input("reference_picture"),
                                      prefix="ref_image_", min=0, max=MAX_REFERENCE_IMAGES,
                                  ),
                                  tooltip="Connect the original image first. Refer to it as <Picture 1> in the edit prompt. "
                                          "Up to nine pictures in connected socket order. No pixel mask is applied."),
                TelaLoRAStack.Input("lora_stack", optional=True),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    def execute(cls, checkpoint, text_encoder, image_vae, prompt, width, height,
                steps, seed, sampler, vram_budget, lora_stack=None,
                reference_images=None, video_vae="auto", runtime_options=None, plato_key="none") -> io.NodeOutput:
        if checkpoint == MISSING_IMAGE_CHECKPOINT:
            raise ValueError(MISSING_IMAGE_CHECKPOINT)
        if text_encoder in (SELECT_ENCODER, "auto", ""):
            raise ValueError("Select the H3 text encoder.")
        if image_vae in (SELECT_VAE, "auto"):
            raise ValueError("Select a MiniMax H3 2D Image VAE.")
        if not prompt.strip():
            raise ValueError("Enter an image prompt.")
        executable = find_executable()
        checkpoint_path = Path(folder_paths.get_full_path_or_raise("diffusion_models", checkpoint)).resolve()
        encoder_path = Path(folder_paths.get_full_path_or_raise("text_encoders", text_encoder)).resolve()
        key_path = (None if plato_key in (None, "none") else
                    Path(folder_paths.get_full_path_or_raise("plato_keys", plato_key)).resolve())
        vae_path = Path(folder_paths.get_full_path_or_raise("vae", image_vae)).resolve()
        references = ordered_reference_pictures(reference_images)
        video_path = None
        if references and video_vae not in (None, "", "auto"):
            video_path = Path(folder_paths.get_full_path_or_raise("vae", video_vae)).resolve()

        task = allocate_comfy_task_directory("mie-tela-image-")
        output = task / "tela.png"
        with temporary_inputs("inputs-", parent=task) as work:
            from .cli_media import runtime_args
            pictures = [save_reference(image, work / f"ref-{index}.png")
                        for index, image in enumerate(references, start=1)]
            settings = spectral_wire_options(runtime_options, executable)
            model = dict(checkpoint=checkpoint_path, text_encoder=encoder_path, image_vae=vae_path,
                         video_vae=video_path, steps=steps, sampler=sampler, vram_budget=vram_budget,
                         extra_loras=tuple(lora_stack or ()), plato_key=key_path)
            try:
                if settings.get("live_preview"):
                    run_image_preview(executable, work, output, settings, pictures, prompt, width, height, seed, model)
                else:
                    prompt_file = work / "prompt.txt"
                    prompt_file.write_text(prompt, encoding="utf-8")
                    command = image_command(
                        executable=executable, prompt_file=prompt_file.relative_to(task), output=Path(output.name),
                        width=width, height=height, seed=seed, **model,
                        reference_images=[picture.relative_to(task) for picture in pictures],
                        runtime_args=runtime_args(settings, h3=True, work=work),
                    )
                    prepare_vram_for_subprocess(model_management)
                    run_output_process(
                        command, output, model_management.throw_exception_if_processing_interrupted,
                        "a rendered still", env=tela_subprocess_env(executable), cwd=task,
                    )
            except BaseException:
                output.unlink(missing_ok=True)
                raise
            image = load_still(output)
        output.unlink(missing_ok=True)
        return io.NodeOutput(image)
