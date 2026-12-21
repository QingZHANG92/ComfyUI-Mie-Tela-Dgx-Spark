"""H3 Replay projection. See Tela v0.5.25 models/common/plato_key.cpp and
models/qwen3vl/qwen3vl.cpp for the key layouts and H3 hidden-state convention.
"""

import logging
import math

import torch


logger = logging.getLogger(__name__)
DONORS = {2048: "qwen3vl_2b", 2560: "qwen3vl_4b", 4096: "qwen3vl_8b"}


def _tensor(data, name, *shapes):
    value = data.get(name)
    if value is None or value.shape not in shapes or not value.is_floating_point():
        actual = "missing" if value is None else f"{value.dtype} {tuple(value.shape)}"
        expected = " or ".join(map(str, shapes))
        raise ValueError(f"Plato Key tensor {name}: expected floating-point {expected}, got {actual}. "
                         "Select a key matching the Qwen3-VL encoder size.")
    value = value.float()
    if not torch.isfinite(value).all():
        raise ValueError(f"Non-finite Plato Key tensor: {name}.")
    return value


def _affine(data, source, target, vision=False):
    suffix = "_vision" if vision else ""
    prefix = "vision_" if vision else ""
    ridge = ("weight" + suffix, "mu_x" + suffix, "mu_y" + suffix)
    rotation = (prefix + "R", prefix + "donor_mean", prefix + "target_mean")
    if any(k in data for k in ridge):
        w, x, y = ridge
        weight = _tensor(data, w, (target, source))
    elif any(k in data for k in rotation):
        w, x, y = rotation
        weight = _tensor(data, w, (source, target)).T
        scale = prefix + "scale"
        if scale in data:
            weight = weight * _tensor(data, scale, (), (1,)).item()
    elif vision:
        return None
    else:
        raise ValueError("Plato Key requires a Ridge or Procrustes projection.")
    return weight, _tensor(data, x, (source,)), _tensor(data, y, (target,))


class PlatoProjection:
    def __init__(self, data, metadata, source, target=5120):
        self.source = source
        self.target = target
        self.text = _affine(data, source, target)
        self.vision = _affine(data, source, target, vision=True)
        self.sink = (_tensor(data, "token0_sink", (target,), (1, target)).reshape(target)
                     if "token0_sink" in data else None)
        self.contrast = float(metadata.get("plato.contrast") or metadata.get("contrast") or 1)
        if not math.isfinite(self.contrast) or self.contrast <= 0:
            raise ValueError("Plato Key contrast must be finite and positive.")

    def __call__(self, hidden, tags):
        if hidden.ndim != 3 or hidden.shape[-1] != self.source:
            raise ValueError("Plato Key source width does not match the donor encoder.")
        if tags is None or tags.shape != (hidden.shape[1],):
            raise ValueError("Expected one ComfyUI MiniMax token tag per Plato Key input row.")
        # Match Tela's BF16 encoder boundary, then do the affine transform in FP32.
        states = hidden.to(torch.bfloat16).float()
        out = states.new_empty((*states.shape[:2], self.target))
        if self.vision is None:
            groups = [(slice(None), self.text)]
        else:
            vision = tags.to(states.device) == 0
            groups = [(~vision, self.text), (vision, self.vision)]
        for rows, affine in groups:
            x = states[:, rows]
            if x.shape[1]:
                weight, mu_x, mu_y = (v.to(states.device) for v in affine)
                out[:, rows] = torch.nn.functional.linear(x - mu_x, weight) * self.contrast + mu_y
        if self.sink is not None and out.shape[1]:
            out[:, 0] = self.sink.to(states.device)
        return out.to(torch.bfloat16).to(hidden.dtype)


def load_plato_clip(encoder_path, key_path, embeddings):
    """Use ComfyUI's H3 tokenizer, vision handling and model management per CLIP instance."""
    import comfy.sd
    import comfy.utils
    from comfy.supported_models_base import ClipTarget
    from comfy.text_encoders import minimax

    sd = comfy.utils.load_torch_file(str(encoder_path), safe_load=True)
    sd = comfy.utils.state_dict_prefix_replace(sd, {"model.language_model.": "model.", "model.visual.": "visual."})
    embed = sd.get("model.embed_tokens.weight")
    if (embed is None or embed.ndim != 2 or embed.shape[1] not in DONORS
            or any(t.dtype not in (torch.float16, torch.bfloat16, torch.float32) for t in sd.values())
            or any(k.endswith((".weight_scale", ".weight_scale_2", ".comfy_quant")) for k in sd)):
        raise ValueError("Plato Key Replay requires a single unquantized Qwen3-VL 2B, 4B or 8B safetensors "
                         "checkpoint with vision weights. Tela-specific quantization is native-only.")
    width = embed.shape[1]
    key, metadata = comfy.utils.load_torch_file(str(key_path), safe_load=True, return_metadata=True)
    projection = PlatoProjection(key, metadata or {}, width)

    class Donor(minimax.MiniMaxQwen3VL):
        model_type = DONORS[width]

        def __init__(self, config_dict, dtype, device, operations):
            # H3 reads the raw last block. The language-generation head is unused.
            super().__init__({**config_dict, "final_norm": False, "lm_head": False}, dtype, device, operations)

    class ProjectedClip(minimax.MiniMaxH3ClipModel):
        def __init__(self, **kwargs):
            super().__init__(model_class=Donor, **kwargs)

        def load_sd(self, weights):
            missing, unexpected = super().load_sd(weights)
            if missing:
                raise ValueError(f"Incomplete Qwen3-VL donor for Plato Key Replay. Missing {missing[0]}.")
            return missing, unexpected

        def encode_token_weights(self, pairs):
            hidden, pooled, extra = super().encode_token_weights(pairs)
            projected = projection(hidden, extra.get("minimax_token_tags"))
            logger.info("H3 Replay Plato Key %d -> %d, %d tokens", width, projection.target, projected.shape[1])
            return projected, pooled, extra

    # Keep the tokenizer's H3 dictionary key local to this wrapper.
    class Encoder(comfy.sd1_clip.SD1ClipModel):
        def __init__(self, **kwargs):
            super().__init__(name="qwen3vl_32b", clip_model=ProjectedClip, **kwargs)

    return comfy.sd.CLIP(ClipTarget(minimax.MiniMaxH3Tokenizer, Encoder), embedding_directory=embeddings,
                         parameters=comfy.utils.calculate_parameters(sd), state_dict=[sd])
