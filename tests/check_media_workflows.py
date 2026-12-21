"""Round-trip the complete templates on an isolated ComfyUI server without submitting a render.

python tests/check_media_workflows.py http://127.0.0.1:18774 [path/to/0.21.0/example_workflows]
Uses bundled Chromium, with system Chrome as a fallback. The optional second directory
overrides the pinned 0.21.0 fixture for offline or shallow checkouts.
"""
import io
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from playwright.sync_api import Error as PlaywrightError, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "5799ce92e99c616759040bead0d324d09f5a8203"


def published_templates(directory):
    try:
        data = subprocess.check_output(
            ["git", "archive", "--format=zip", BASELINE, "--", "example_workflows"], cwd=ROOT)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit("Fetch 0.21.0 commit 5799ce9 or supply its example_workflows directory.") from exc
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.name.startswith(("Tela Viggle", "Tela Ideogram")) and path.suffix == ".json":
                (directory / path.name).write_bytes(archive.read(name))
    return directory


def launch_browser(pw):
    try:
        browser = pw.chromium.launch(headless=True)
    except PlaywrightError:
        print("Bundled Chromium unavailable. Trying system Chrome.", flush=True)
        try:
            return pw.chromium.launch(headless=True, channel="chrome")
        except PlaywrightError as exc:
            raise SystemExit("Install Chromium with python -m playwright install chromium") from exc
    return browser


ROUND_TRIP = """async ([graph, id, mode]) => {
    const wait = () => new Promise(resolve => setTimeout(resolve, 140));
    await app.loadGraphData(graph);
    await wait();
    const node = () => app.graph.getNodeById(id);
    const widget = name => node().widgets.find(w => w.name === name);
    if (mode) {
        const size = widget("size_mode");
        size.value = mode;
        size.callback?.(mode);
        await wait();
    }
    const snapshots = [];
    for (let i = 0; i < 2; i++) {
        const { workflow, output } = await app.graphToPrompt();
        const visible = node().widgets.filter(w => !w.hidden).map(w => w.name);
        const options = app.graph._nodes.find(n => n.type === "MieTelaViggleOptions");
        const pins = options?.widgets.filter(w => w.name.startsWith("Pin Picture ")).length;
        const nodes = workflow.nodes.map(n => ({id: n.id, inputs: n.inputs}));
        snapshots.push({inputs: output[id].inputs, links: workflow.links, nodes, visible, pins});
        if (!i) {
            await app.loadGraphData(workflow);
            await wait();
        }
    }
    return snapshots;
}"""


def check_links(graph, before, after, label):
    # Some frontends omit widget-only slots or Autogrow placeholders when serializing.
    # Match the actual input names across versions and require stable slots on reload.
    def connections(data):
        nodes = {n["id"]: n for n in data["nodes"]}
        wires = []
        for key, source, output, target, slot, kind in data["links"]:
            port = nodes[target]["inputs"][slot]
            assert port["link"] == key, (label, key, port)
            wires.append((key, source, output, target, port["name"], kind))
        return sorted(wires)

    assert sorted(before["links"]) == sorted(after["links"]), label
    assert connections(graph) == connections(before) == connections(after), label


def check_canvas(page, path, graph, render):
    """Canvas derives size from its image. Test both inpainting and full-image editing."""
    ports = {p["name"]: p["link"] for p in render["inputs"] if p.get("link") is not None}
    assert {"options", "canvas", "mask"} <= ports.keys(), path.name
    edges = {edge[0]: edge for edge in graph["links"]}
    for masked in (True, False):
        fixture = deepcopy(graph)
        if not masked:
            link = edges[ports["mask"]]
            nodes = {n["id"]: n for n in fixture["nodes"]}
            nodes[link[1]]["outputs"][link[2]]["links"].remove(link[0])
            nodes[link[3]]["inputs"][link[4]]["link"] = None
            fixture["links"].remove(link)
        label = (path.name, "inpaint" if masked else "img2img")
        before, after = page.evaluate(ROUND_TRIP, [fixture, render["id"], None])
        check_links(fixture, before, after, label)
        values = before["inputs"]
        assert values == after["inputs"], label
        assert ("mask" in values) == masked, label
        assert not {"width", "height", "size_mode"}.intersection(values), label
        for name, link_id in ports.items():
            if name != "mask" or masked:
                _, source, slot, *_ = edges[link_id]
                assert values[name] == [str(source), slot], (label, name)
        for name, expected in render["widgets_values_named"].items():
            if name != "control_after_generate":
                assert values[name] == expected, (label, name)
    print("OK", path.name, "2 round trips (inpaint, img2img)", flush=True)


def check_dgx(page, path):
    graph = json.loads(path.read_text(encoding="utf8"))
    render = next(n for n in graph["nodes"] if n["type"] in {"MieTelaImage", "MieTelaFL2VASamplerV2"})
    before, after = page.evaluate(ROUND_TRIP, [graph, render["id"], None])
    check_links(graph, before, after, path.name)
    values = before["inputs"]
    assert values == after["inputs"], path.name
    for name, value in render["widgets_values_named"].items():
        if name != "control_after_generate":
            assert values[name] == value, (path.name, name)
    for _, source, output, target, slot, _ in graph["links"]:
        if target == render["id"]:
            key = render["inputs"][slot]["name"]
            assert values[key] == [str(source), output], (path.name, key)
    print("OK", path.name, "round trip", flush=True)


def check(page, path, published):
    graph = json.loads(path.read_text(encoding="utf8"))
    types = {"MieTelaViggleRemakeV2", "MieTelaIdeogramImageV2", "MieTelaIdeogramCanvasV2"}
    renders = [n for n in graph["nodes"] if n["type"] in types]
    assert len(renders) == 1, f"{path.name}: expected one supported media renderer, got {len(renders)}"
    render = renders[0]
    if render["type"] == "MieTelaIdeogramCanvasV2":
        return check_canvas(page, path, graph, render)
    viggle = "Viggle" in render["type"]
    modes = ["Custom", "Match Source", "Megapixels", "Tela Default"] if viggle else ["custom", "match first picture"]
    refs = {p["name"] for p in render["inputs"] if p["name"].startswith("reference_images.") and p.get("link") is not None}
    for mode in [None, *modes]:
        before, after = page.evaluate(ROUND_TRIP, [graph, render["id"], mode])
        label = (path.name, mode)
        check_links(graph, before, after, label)
        values = before["inputs"]
        assert values == after["inputs"], label
        assert refs == {key for key in values if key.startswith("reference_images.")}, label
        assert values["seed"] == render["widgets_values_named"]["seed"], label
        assert values["size_mode"] == (mode or ("Custom" if viggle and published else render["widgets_values_named"]["size_mode"])), label
        for snapshot in (before, after):
            for dim in ("width", "height"):
                assert (dim in snapshot["visible"]) == (values["size_mode"].lower() == "custom"), label
            if viggle:
                assert ("megapixels" in snapshot["visible"]) == (values["size_mode"] == "Megapixels"), label
                assert "size" not in snapshot["visible"], label
                assert snapshot["pins"] == int("Edit" in path.name), label
        if viggle and published and mode is None:
            assert f"{values['width']}x{values['height']}" == render["widgets_values_named"]["size"], label
    print("OK", path.name, len(modes) + 1, "round trips", flush=True)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or not __debug__:
        raise SystemExit("Run without -O: python tests/check_media_workflows.py URL [0.21.0/example_workflows]")
    with TemporaryDirectory() as temp, sync_playwright() as pw:
        published = Path(sys.argv[2]) if len(sys.argv) == 3 else published_templates(Path(temp))
        browser = launch_browser(pw)
        page = browser.new_page()
        page.goto(sys.argv[1], wait_until="domcontentloaded")
        page.wait_for_function("!!window.app?.graph && !!window.app?.graphToPrompt")
        page.wait_for_timeout(1300)
        page.keyboard.press("Escape")
        for name in ("Image", "FL2VA"):
            check_dgx(page, ROOT / "example_workflows" / f"DGX Spark H3 {name}.json")
        for index, directory in enumerate([ROOT / "example_workflows", published]):
            paths = sorted(directory.glob("Tela Viggle*.json")) + sorted(directory.glob("Tela Ideogram*.json"))
            assert len(paths) >= 5, directory
            if index == 0:
                assert directory / "Tela Ideogram Canvas V2.json" in paths, directory
            for path in paths:
                check(page, path, index > 0)
        browser.close()
