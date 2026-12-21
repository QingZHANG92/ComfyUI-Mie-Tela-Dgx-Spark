"""Accept the short-lived DynamicCombo API as well as the original flat size fields."""


def upgrade_prompt(data):
    prompt = data.get("prompt")
    if not isinstance(prompt, dict):
        return data
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        kind = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(inputs, dict) or "size_mode" not in inputs:
            continue
        if kind == "MieTelaIdeogramImageV2":
            if inputs["size_mode"] == "match first picture":
                inputs.setdefault("width", 1024)
                inputs.setdefault("height", 1024)
        elif kind in ("MieTelaViggleRemake", "MieTelaViggleRemakeV2"):
            inputs.setdefault("size", "")
        else:
            continue
        for key in ("width", "height", "megapixels"):
            if "size_mode." + key in inputs:
                inputs.setdefault(key, inputs.pop("size_mode." + key))
    return data
