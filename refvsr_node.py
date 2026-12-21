"""TaoMate-RefVSR can refine generated latents or a video canvas."""
from comfy_api.latest import io

from .backend import allocate_comfy_task_directory, temporary_inputs
from .cli_media import (pictures_input, run_cli, runtime_args, video_output, video_source,
                        weight_input, weight_path, write_pictures, write_prompt)
from .lora_modes import lora_arguments
from .nodes import TelaRuntimeNode
from .sampler_node import effective_vram_budget
from .sampler_v2 import TelaModel, TelaOptions, settings_schema


class TelaRefVSRSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return settings_schema("MieTelaRefVSRSettings", "Tela RefVSR Settings", [
            weight_input("upscale_model", "latent_upscale_models", "TaoMate RefVSR Upsampler"),
            io.Float.Input("scale", default=2.0, min=1.0, max=4.0, step=0.05),
            io.Float.Input("denoise", default=0.5, min=0.01, max=1.0, step=0.01),
            io.Int.Input("steps", default=2, min=1, max=2,
                         tooltip="Refinement steps only. Add the matching TaoMate adapter to Tela H3 Models."),
        ])

    @classmethod
    def execute(cls, upscale_model, scale=2., denoise=0.5, steps=2, options=None):
        if type(steps) is not int or steps not in (1, 2) or not 0 < denoise <= 1 or not 1 <= scale <= 4:
            raise ValueError("RefVSR requires 1 or 2 steps, denoise in (0, 1] and scale from 1 to 4.")
        spec = dict(mode="refvsr", path=str(weight_path("latent_upscale_models", upscale_model)),
                    scale=scale, denoise=denoise, steps=steps)
        return io.NodeOutput({**(options or {}), "native_upscale": spec})


class TelaVideoEncodingOptions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return settings_schema("MieTelaVideoEncodingOptions", "Tela Video Encoding Options", [
            io.DynamicCombo.Input("codec", options=[
                io.DynamicCombo.Option("auto", []),
                io.DynamicCombo.Option("h264_nvenc", [io.Combo.Input("preset", default="p4",
                    options=[f"p{i}" for i in range(1, 8)])]),
                io.DynamicCombo.Option("libx264", [io.Combo.Input("preset", default="medium", options=[
                    "ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow", "placebo"])]),
            ], tooltip="For Tela CLI video files only. ComfyUI Save Video has its own encoder."),
        ])

    @classmethod
    def execute(cls, codec, options=None):
        return io.NodeOutput({**(options or {}), "video_codec": codec["codec"],
                              "video_preset": codec.get("preset") if codec["codec"] != "auto" else None})


class TelaRefVSRVideo(TelaRuntimeNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MieTelaRefVSRVideo", display_name="Tela RefVSR Video 🐑", category="Mie/Tela",
            description="Upscale an existing video with Ref2VA, the TaoMate adapter and RefVSR Settings.",
            inputs=[TelaModel.Input("model"), TelaOptions.Input("options"), io.Video.Input("video"),
                    io.String.Input("prompt", multiline=True),
                    io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                    pictures_input()],
            outputs=[io.Video.Output("video")],
        )

    @classmethod
    def execute(cls, model, options, video, prompt, seed, reference_images=None):
        settings = dict(options)
        spec = settings.pop("native_upscale", None)
        if not spec or spec["mode"] != "refvsr":
            raise ValueError("Connect Tela RefVSR Settings to Tela RefVSR Video.")
        checkpoint = weight_path("diffusion_models", model["checkpoint"])
        vae = weight_path("vae", model["video_vae"])
        budget = effective_vram_budget(settings.get("vram_budget", "auto"), settings.get("custom_vram_budget", ""))
        task = allocate_comfy_task_directory("mie-tela-refvsr-")
        with temporary_inputs("inputs-", parent=task) as work:
            args = ["--checkpoint", str(checkpoint),
                    "--text-encoder", str(weight_path("text_encoders", model["text_encoder"])),
                    "--video-vae", str(vae), "--video-vae-decode", str(vae),
                    "--audio-vae", str(weight_path("vae", model["audio_vae"])),
                    "--canvas", str(video_source(video, work)), "--prompt", write_prompt(work, prompt),
                    "--seed", str(seed), "--vram-budget", budget, "--latent-upscaler",
                    f"{spec['path']}:x{spec['scale']:g}:denoise={spec['denoise']:g}:steps={spec['steps']}"]
            for item in lora_arguments(checkpoint, model.get("lora_stack") or ()):
                args.extend(["--lora", item])
            for pic in write_pictures(reference_images, work):
                args.extend(["--ref", str(pic)])
            args.extend(runtime_args(settings, h3=True, work=work))
            output = run_cli(task, args, "refvsr.mp4")
        return video_output(output)
