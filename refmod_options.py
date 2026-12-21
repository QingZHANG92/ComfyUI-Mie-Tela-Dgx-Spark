"""Ref2VA reference files and optional MiniMaxH3Mod loader output."""
from dataclasses import dataclass
import json
from pathlib import Path

import folder_paths
from comfy_api.latest import io

from .sampler_v2 import settings_schema


def register_refmods():
    folder_paths.add_model_folder_path("refmods", str(Path(folder_paths.models_dir) / "refmods"))


def filenames():
    return [name for name in folder_paths.get_filename_list("refmods") if name.lower().endswith(".safetensors")]


@dataclass(frozen=True)
class RefMod:
    source: object
    strength: float
    copies: int

    def argument(self, work, index):
        path = self.source
        if not isinstance(path, Path):
            # Load H3 RefMods expands bundles and copies. Do not reopen its source
            # file: a slot can select just one member, or have no file at all.
            from safetensors.torch import save_file
            mod = self.source
            path = work / f"refmod-{index}.safetensors"
            save_file({"latent": mod.latent.detach().cpu().contiguous()}, str(path),
                      metadata={"refmod_meta": json.dumps(mod.metadata())})
        return f"{path}:{self.strength}:{self.copies}"


def check_values(strength, copies, label):
    if type(strength) not in (float, int) or not 0 <= strength <= 1:
        raise ValueError(f"{label}: strength must be between 0 and 1.")
    if type(copies) is not int or not 1 <= copies <= 10:
        raise ValueError(f"{label}: copies must be an integer from 1 to 10.")


def loader_entries(refmods):
    if refmods is None:
        return
    if not isinstance(refmods, (list, tuple)):
        raise ValueError("Connect the H3_REF_MODS output of Load H3 RefMods or Load H3 RefMod Axis.")
    for i, entry in enumerate(refmods, 1):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"H3_REF_MODS item {i}: expected a (mod, strength) pair.")
        mod, strength = entry
        check_values(strength, 1, f"H3_REF_MODS item {i}")
        if not strength:
            continue
        if not callable(getattr(mod, "metadata", None)) or not hasattr(mod, "latent"):
            raise ValueError(f"H3_REF_MODS item {i}: expected a MiniMaxH3Mod latent with metadata.")
        yield RefMod(mod, float(strength), 1)


def file_entries(refmod, strength, copies, extra_refmods):
    try:
        rows = json.loads(extra_refmods or "[]")
    except (TypeError, ValueError) as exc:
        raise ValueError("extra_refmods must be a JSON list of RefMod rows.") from exc
    if not isinstance(rows, list):
        raise ValueError("extra_refmods must be a JSON list of RefMod rows.")
    names = None
    for i, row in enumerate([dict(refmod=refmod, strength=strength, copies=copies), *rows], 1):
        if not isinstance(row, dict) or not isinstance(row.get("refmod"), str):
            raise ValueError(f"RefMod {i}: select a RefMod file.")
        name = row["refmod"]
        weight, count = row.get("strength", 1.0), row.get("copies", 1)
        check_values(weight, count, f"RefMod {i}")
        if name == "none" or not weight:
            continue
        if names is None:
            names = {n.replace(chr(92), "/"): n for n in filenames()}
        file = names.get(name.replace(chr(92), "/"))
        if not file:
            raise ValueError(f"RefMod {i}: {name} is missing. Select a file from models/refmods.")
        path = Path(folder_paths.get_full_path_or_raise("refmods", file)).resolve()
        yield RefMod(path, float(weight), count)


class TelaRefModOptions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return settings_schema("MieTelaRefModOptions", "Tela RefMod Options", [
            io.Combo.Input("refmod", options=["none", *filenames()], default="none",
                           tooltip="Ref2VA generation, refinement or continuation. Select a file in models/refmods to add a row. Choose none to remove it."),
            io.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.01,
                           tooltip="0 skips this file. 1 applies full strength."),
            io.Int.Input("copies", default=1, min=1, max=10, step=1,
                         tooltip="Repeat the reference tokens. More copies use more context."),
            io.String.Input("extra_refmods", default="[]", optional=True, socketless=True, dynamic_prompts=False),
        ], extra_inputs=[io.Custom("H3_REF_MODS").Input("refmods", optional=True,
                         tooltip="Optional Load H3 RefMods or Axis output. Applied before this node's file rows.")])

    @classmethod
    def execute(cls, refmod="none", strength=1.0, copies=1, extra_refmods="[]", options=None, refmods=None):
        settings = dict(options or {})
        entries = (*loader_entries(refmods), *file_entries(refmod, strength, copies, extra_refmods))
        if entries:
            settings["refmod_entries"] = (*settings.get("refmod_entries", ()), *entries)
        return io.NodeOutput(settings)
