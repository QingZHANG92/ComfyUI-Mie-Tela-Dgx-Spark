"""Build H3 reference blocks for replay, where Tela reads an already packed request."""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

_RETENTION = {"fully_preserved": 1., "partially_preserved": .7, "attribute_transfer": .4, "weak_reference": .15}
_LEGACY = {"flat": ("constant", "linear", 1), "fade_in": ("concept_at_end", "linear", 1),
           "fade_out": ("concept_at_start", "linear", 1), "bump": ("concept_at_end", "bump", 1),
           "dip": ("constant", "dip", 1)}


def _member_keys(source, f):
    header = f.metadata() or {}
    raw = header.get("refmod_meta", header.get("audio_refmod_meta"))
    if raw is None:
        sidecar = source.with_suffix(".json")
        if not sidecar.is_file():
            raise ValueError("missing RefMod metadata")
        raw = sidecar.read_text("utf8")
    meta = json.loads(raw)
    if not isinstance(meta, dict):
        raise ValueError("invalid RefMod metadata")
    if meta.get("kind") == "bundle":
        members = meta.get("members")
        if meta.get("_format_version") != 5 or not isinstance(members, list) or not 1 <= len(members) <= 256:
            raise ValueError("expected a v5 RefMod bundle with 1..256 members")
        for i, member in enumerate(members):
            yield member, f"ref_{i}"
    else:
        yield meta, "latent"


def _kind(meta, shape):
    kind = meta.get("kind")
    if kind not in ("image", "video", "audio"):
        kind = "audio" if len(shape) == 4 else "image" if len(shape) == 5 and shape[2] == 1 else "video"
    return kind


def file_counts(source):
    """Inspect only the header. Do not materialize or transform any reference tensors."""
    from safetensors import safe_open
    counts = dict(image=0, audio=0, video=0)
    with safe_open(str(source), framework="pt", device="cpu") as f:
        for meta, key in _member_keys(source, f):
            if not isinstance(meta, dict):
                raise ValueError("invalid RefMod member")
            shape = f.get_slice(key).get_shape()
            if len(shape) not in (4, 5):
                raise ValueError("invalid RefMod shape")
            counts[_kind(meta, shape)] += 1
    return counts


def _members(source):
    if not isinstance(source, Path):
        # The external loader has already selected members and expanded copies.
        yield source.metadata(), source.latent
        return

    from safetensors import safe_open
    with safe_open(str(source), framework="pt", device="cpu") as f:
        for meta, key in _member_keys(source, f):
            yield meta, f.get_tensor(key)


def _curve(spec):
    if isinstance(spec, str):
        return _LEGACY.get(spec.lower())
    if not isinstance(spec, (list, tuple)) or len(spec) != 3:
        return None
    direction, shape, value = spec
    if not isinstance(direction, str) or not isinstance(shape, str) or type(value) not in (int, float) or not math.isfinite(value):
        return None
    direction = {"increase": "concept_at_end", "decrease": "concept_at_start"}.get(direction.lower(), direction.lower())
    if direction not in ("constant", "concept_at_start", "concept_at_middle", "concept_at_end", "concept_at_ends"):
        return None
    if shape.lower() not in ("linear", "ease", "sigmoid", "tanh", "quadratic", "cubic", "exponential",
                              "stair", "elastic", "bump", "dip"):
        return None
    return direction, shape.lower(), max(0., min(1., value))


def _frame_weights(curve, t):
    direction, shape, amount = curve
    x = torch.linspace(0., 1., t, dtype=torch.float64)
    if shape == "linear":
        y = torch.ones_like(x) if direction == "constant" else x
    elif shape == "ease":
        y = x.square() * (3 - 2*x)
    elif shape == "sigmoid":
        y = torch.sigmoid(12 * (x - .5))
    elif shape == "tanh":
        y = (torch.tanh(8 * (x - .5)) + 1) / 2
    elif shape == "quadratic":
        y = x.square()
    elif shape == "cubic":
        y = x.pow(3)
    elif shape == "exponential":
        y = x.exp2() - 1
    elif shape == "stair":
        y = (x * 4).floor().clamp_max(3) / 3
    elif shape == "elastic":
        y = (-10*x).exp2() * torch.sin((10*x - .75) * (2*math.pi/3)) + 1
        y[0], y[-1] = 0., 1.
    elif shape == "bump":
        y = 1 - (2*x - 1).abs()
    else:
        y = (2*x - 1).abs()
    if direction == "concept_at_start":
        y = 1 - y
    elif direction == "concept_at_middle":
        y = 1 - (2*y - 1).abs()
    elif direction == "concept_at_ends":
        y = (2*y - 1).abs()
    return (amount * y).clamp(0, 1).float()


def _weaken(latent, strength, config, audio):
    # Match Tela refmod::weaken: retention and frame curves blend toward a
    # downsampled reference, not toward black. Each copy is augmented later.
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except ValueError:
            config = {}
    config = config if isinstance(config, dict) else {}
    retention = config.get("retention")
    if isinstance(retention, str):
        retention = _RETENTION.get(retention.lower())
    if type(retention) in (int, float) and math.isfinite(retention):
        strength *= max(0., min(1., retention))
    curve = _curve(config.get("curve"))
    t = latent.shape[-1 if audio else 2]
    if curve and t == 1 and curve[0] != "constant":
        strength = min(strength, curve[2])
    if strength <= 0:
        return None
    if curve and t > 1:
        strength = strength * _frame_weights(curve, t).view((1, 1, 1, t) if audio else (1, 1, t, 1, 1))
    elif strength == 1:
        return latent
    if audio:
        small = F.adaptive_avg_pool1d(latent.flatten(1, 2), max(1, t // 8))
        blurred = F.interpolate(small, size=t, mode="linear", align_corners=False)
    else:
        h, w = latent.shape[-2:]
        small = F.adaptive_avg_pool2d(latent.flatten(1, 2), (max(1, h // 8), max(1, w // 8)))
        blurred = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    return strength * latent + (1 - strength) * blurred.reshape_as(latent)


def _block(meta, data, strength):
    if not isinstance(meta, dict) or not isinstance(data, torch.Tensor) or not data.is_floating_point():
        raise ValueError("expected RefMod metadata and a floating point latent")
    kind = _kind(meta, data.shape)
    audio = kind == "audio"
    if audio:
        if data.ndim != 4 or data.shape[:3] != (1, 32, 2) or data.shape[-1] < 1:
            raise ValueError("expected audio [1,32,2,T]")
    else:
        if data.ndim != 5 or data.shape[:2] != (1, 24) or min(data.shape) < 1 or any(n % 2 for n in data.shape[-2:]):
            raise ValueError("expected visual [1,24,T,H,W] with positive dimensions and even H/W")
        t, h, w = data.shape[2:]
        if kind == "image" and t != 1:
            raise ValueError("image RefMod requires T=1")
    latent = _weaken(data.detach().to("cpu", torch.float32), strength, meta.get("refmod_config"), audio)
    if latent is None:
        return None
    if audio:
        return dict(kind=kind, ref_audio_t=latent.shape[-1], audio_latent=latent)
    block = dict(kind=kind, latent_h=h, latent_w=w, latent=latent)
    if kind == "video":
        block.update(latent_t=t, ref_audio_t=0, audio_latent=None)
    return block


def replay_blocks(entries):
    from safetensors import SafetensorError
    blocks = []
    for index, entry in enumerate(entries, 1):
        try:
            for meta, data in _members(entry.source):
                block = _block(meta, data, entry.strength)
                if block is not None:
                    blocks.extend(block.copy() for _ in range(entry.copies))
        except (OSError, ValueError, SafetensorError) as exc:
            name = entry.source.name if isinstance(entry.source, Path) else "H3_REF_MODS"
            raise ValueError(f"RefMod {index} ({name}): {exc}") from exc
    return blocks
