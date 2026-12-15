// Run with node tests/test_workflows.mjs. ComfyUI supplies app/api in the browser.
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { runInNewContext } from "node:vm";

const read = path => readFileSync(new URL(path, import.meta.url), "utf8");
let extension;
const app = { registerExtension(ext) { extension = ext; } };
runInNewContext(read("../js/sampler_steps.js").replace(/^import .*;$/gm, ""), { app, api: {} });
const graphs = readdirSync(new URL("../example_workflows/", import.meta.url)).filter(s => s.endsWith(".json"));
for (const file of graphs) assert(!file.endsWith("🐑.json"), file);
for (const doc of ["README.md", "README_CN.md"]) {
    const links = [...read("../" + doc).matchAll(/\]\(example_workflows\/([^)]+\.json)\)/g)];
    const files = new Set(links.map(match => decodeURIComponent(match[1])));
    assert.deepEqual(files, new Set(graphs), doc + " example links");
}
// Older V1 examples saved Video Shift and Prompt before the optional VRAM budget.
for (const type of ["MieTelaFL2VASampler", "MieTelaRef2VASampler"]) {
    const values = ["model", "encoder", "video", "audio", "empty latent", "pika_6", 6, 1, 42, "fixed"];
    const node = { type, widgets_values: [...values, 12, "prompt", "8gb"] };
    extension.beforeConfigureGraph({ nodes: [node] });
    assert.deepEqual(node.widgets_values, [...values, "8gb", 12, "prompt"]);
}
let samplers = 0, links = 0;
for (const type of ["MieTelaFL2VASampler", "MieTelaRef2VASampler", "MieTelaRuntimeSettings"]) {
    for (const value of ["Follow Server Default", "Automatic", "Release After Run"]) {
        const widgets = [{name: "prompt", value}, {name: "residency_policy", value}];
        extension.loadedGraphNode({type, widgets});
        assert.equal(widgets[0].value, value);
        assert.equal(widgets[1].value, value === "Follow Server Default" ? "Automatic" : value);
    }
}
class NativeUpscaleNode {
    size = [300, 200];
    computeSize() { return this.size; }
    setSize(size) { this.size = size; }
}
extension.beforeRegisterNodeDef(NativeUpscaleNode, { name: "MieTelaNativeUpscaleSettings" });
const up = new NativeUpscaleNode();
const controls = ["upscale_model", "mode", "scale", "refine_denoise", "low_res_steps", "high_res_steps", "split_sigma"];
up.widgets = controls.map(name => ({name}));
up.onNodeCreated();
for (const mode of ["M+N", "off", "denoise", "upscale_only", "M+N"]) {
    up.widgets[1].value = mode;
    up.widgets[1].callback(mode);
    up.onConfigure();
    assert.equal(up.widgets[3].hidden, mode !== "denoise");
    assert.equal(up.widgets[4].hidden, mode !== "M+N");
    assert.equal(up.widgets[5].hidden, mode !== "M+N");
    assert.equal(up.widgets[6].hidden, mode !== "M+N");
    assert.deepEqual(up.widgets.map(w => w.name), controls);
}
class ImageNode {}
extension.beforeRegisterNodeDef(ImageNode, { name: "MieTelaImage" });
const imageNode = new ImageNode();
const order = ["checkpoint", "text_encoder", "image_vae", "prompt", "width", "height", "steps",
               "seed", "control_after_generate", "sampler", "vram_budget"];
imageNode.widgets = [...order, "video_vae"].map(name => ({ name }));
imageNode.onNodeCreated();
assert.deepEqual(imageNode.widgets.map(w => w.name), [...order.slice(0, 3), "video_vae", ...order.slice(3)]);
for (const tail of [[], ["my-video.safetensors"]]) {
    const old = ["m", "t", "i", "edit", 1024, 768, 0, 42, "fixed", "euler", "8gb"];
    const legacy = { type: "MieTelaImage", widgets_values: [...old, ...tail] };
    extension.beforeConfigureGraph({ nodes: [legacy] });
    assert.deepEqual(legacy.widgets_values, [...old.slice(0, 3), tail[0] ?? "auto", ...old.slice(3)]);
}
for (const file of graphs) {
    const graph = JSON.parse(read("../example_workflows/" + file));
    const nodes = new Map(graph.nodes.map(node => [node.id, node]));
    assert.equal(nodes.size, graph.nodes.length, file);
    const canvas = graph.nodes.find(n => n.type === "EmptyMiniMaxH3LatentAV");
    if (file === "DGX Spark H3 FL2VA.json") {
        assert.deepEqual(canvas.widgets_values, [320, 192, 22]);
        assert(canvas.inputs.every(input => input.link === null));
        const settings = graph.nodes.find(n => n.type === "MieTelaNativeUpscaleSettings");
        assert.deepEqual(settings.widgets_values, ["minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
            "M+N", 2, 0.2, 4, 2, 0]);
        assert.equal(graph.nodes.find(n => n.type === "CreateVideo").widgets_values[0], 24);
    } else if (canvas) {
        const source = (node, name, slot) => {
            const input = node.inputs.find(p => p.name === name);
            const edge = graph.links.find(l => l[0] === input?.link);
            assert.equal(edge?.[2], slot, file + " " + node.type + "." + name);
            return nodes.get(edge[1]);
        };
        const resolution = source(canvas, "width", 0);
        assert.equal(resolution.type, "ResolutionSelector", file);
        assert.equal(source(canvas, "height", 1), resolution, file);
        const portrait = resolution.widgets_values[0] === "9:16 (Portrait Widescreen)";
        const [w, h] = portrait ? [544, 960] : [960, 544];
        assert.deepEqual(resolution.widgets_values, [portrait ? "9:16 (Portrait Widescreen)" : "16:9 (Widescreen)", 0.5, 32], file);
        assert.deepEqual(canvas.widgets_values, [w, h, 124], file);
        const frames = source(canvas, "length", 1);
        assert.equal(frames.type, "ComfyMathExpression", file);
        assert.equal(frames.widgets_values[0], "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17", file);
        const duration = source(frames, "values.a", 0);
        assert.equal(duration.type, "PrimitiveFloat", file);
        assert.deepEqual(duration.widgets_values, [5], file);
        for (const node of graph.nodes) {
            if (node.type === "CreateVideo") assert.equal(node.widgets_values[0], 24, file);
            if (node.type === "ImageScale") {
                assert.equal(source(node, "width", 0), resolution, file);
                assert.equal(source(node, "height", 1), resolution, file);
            }
            if (node.type === "MiniMaxH3LatentUpscaleWithModel") {
                for (const [slot, dim] of ["width", "height"].entries()) {
                    const scale = source(node, dim, 1);
                    assert.equal(scale.type, "ComfyMathExpression", file);
                    assert.equal(scale.widgets_values[0], "a * 2", file);
                    assert.equal(source(scale, "values.a", slot), resolution, file);
                }
                assert.deepEqual(node.widgets_values, [2 * w, 2 * h], file);
            }
        }
    }
    for (const [id, from, output, to, input] of graph.links) {
        assert(nodes.get(from)?.outputs[output].links?.includes(id), file + " source link " + id);
        assert.equal(nodes.get(to)?.inputs[input].link, id, file + " target link " + id);
        links++;
    }
    extension.beforeConfigureGraph(graph);
    for (const node of graph.nodes) {
        if (node.type === "MieTelaAddLoRA") {
            assert.equal(node.widgets_values[2], "auto", file);
            assert.equal(node.widgets_values_named.apply_mode, "auto", file);
        }
        if (node.type === "MieTelaRuntimeSettings") {
            assert.deepEqual(node.widgets_values, Object.values(node.widgets_values_named), file);
            assert.deepEqual(node.widgets_values.slice(4), ["Automatic", "default", "auto"], file);
        }
    }
    if (file.startsWith("Tela FL2VA Sampler") || file.startsWith("Tela FL2VA Preview and VRAM Budget")) {
        const lora = graph.nodes.find(n => n.type === "MieTelaAddLoRA");
        assert.match(lora.widgets_values[0], /pika_h3_flex_fl2va_v1_bf16\.safetensors$/, file);
        assert.equal(lora.widgets_values_named.lora, lora.widgets_values[0], file);
        const v2 = file.includes("V2");
        const sampler = graph.nodes.find(n => n.type === (v2 ? "MieTelaFL2VASamplerV2" : "MieTelaFL2VASampler"));
        const {sampler: preset, steps, denoise, video_shift} = sampler.widgets_values_named;
        assert.deepEqual([preset, steps, denoise, video_shift], ["pika_6", 6, 1, 12], file);
        const indices = v2 ? [4, 3, 6, 7] : [5, 6, 7, 11];
        assert.deepEqual(indices.map(i => sampler.widgets_values[i]), [preset, steps, denoise, video_shift], file);
    }
    if (file === "Tela Pika Native Upscale V2.json" || file === "Tela Native Upscale V2.json") {
        const pika = file.includes("Pika");
        const native = graph.nodes.find(n => n.type === "MieTelaNativeUpscaleSettings");
        assert.deepEqual(native.widgets_values, Object.values(native.widgets_values_named));
        assert.equal(native.widgets_values_named.mode, "M+N");
        assert.equal(native.widgets_values_named.low_res_steps, pika ? 4 : 3);
        assert.equal(native.widgets_values_named.high_res_steps, pika ? 2 : 1);
        assert.equal(graph.nodes.find(n => n.type === "MieTelaFL2VASamplerV2").widgets_values_named.sampler, pika ? "pika_6" : "euler");
    }
    if (file === "Tela Color Match and H3 Soft.json") {
        const source = (type, input) => {
            const target = graph.nodes.find(n => n.type === type);
            const wire = target.inputs.find(i => i.name === input).link;
            const [, from, slot] = graph.links.find(([id]) => id === wire);
            return [nodes.get(from).type, slot];
        };
        assert.deepEqual(source("MieTelaColorMatch", "images"), ["GetVideoComponents", 0]);
        assert.deepEqual(source("MieTelaH3Soft", "images"), ["MieTelaColorMatch", 0]);
        assert.deepEqual(source("CreateVideo", "images"), ["MieTelaH3Soft", 0]);
        assert.deepEqual(source("CreateVideo", "audio"), ["GetVideoComponents", 1]);
        assert.deepEqual(source("CreateVideo", "fps"), ["GetVideoComponents", 2]);
    }
    for (const image of graph.nodes.filter(node => node.type === "MieTelaImage")) {
        if (file === "DGX Spark H3 Image.json") {
            assert.equal(image.widgets_values[0], "minimax_h3_image_pruned_bf16.safetensors");
            assert.deepEqual(image.widgets_values.slice(5, 7), [512, 512]);
        }
        const expected = file === "Tela H3 Image Edit.json"
            ? "MiniMax-H3\\minimax_h3_video_vae_int8_convrot.safetensors" : "auto";
        assert.equal(image.widgets_values[3], expected);
        assert.equal(image.widgets_values_named.video_vae, expected);
    }
    if (file === "Tela H3 Image Edit.json") {
        const edit = graph.nodes.find(n => n.type === "MieTelaImage");
        const original = edit.inputs.find(i => i.name === "reference_images.ref_image_0");
        const connection = graph.links.find(([id]) => id === original.link);
        assert.equal(nodes.get(connection[1]).type, "LoadImage");
        assert.equal(connection[2], 0);
        assert.match(edit.widgets_values[4], /<Picture 1>/);
        assert.equal(edit.widgets_values_named.prompt, edit.widgets_values[4]);
        assert(graph.links.some(([, from,, to]) => from === edit.id && nodes.get(to).type === "SaveImage"));
    }
    const once = JSON.stringify(graph);
    extension.beforeConfigureGraph(graph);
    assert.equal(JSON.stringify(graph), once, "Repeated migration changed " + file);
    for (const node of graph.nodes) {
        if (!["MieTelaFL2VASampler", "MieTelaRef2VASampler"].includes(node.type)) continue;
        const values = node.widgets_values;
        assert(["input latent", "empty latent"].includes(values[4]), file);
        assert.match(values[10], /^(auto|\d+gb)$/, file);
        assert.equal(typeof values[11], "number", file);
        assert.equal(typeof values[12], "string", file);
        samplers++;
    }
}
assert(graphs.length && samplers);
const widgets = ["text_encoder", "image_vae", "video_vae"].map(name => ({
    name, value: "dir\\model.safetensors", options: {values: ["dir/model.safetensors"]},
}));
app.graph = { _nodes: [{type: "MieTelaImage", widgets}] };
extension.afterConfigureGraph();
for (const widget of widgets) assert.equal(widget.value, widget.options.values[0]);

// The original three widgets stay in place. Only extra_loras persists the dynamic rows.
runInNewContext(read("../js/lora_rows.js").replace(/^import .*;$/gm, ""), { app });
class LoRANode {
    inputs = [];
    size = [320, 120];
    widgets = [
        { name: "lora", value: "none", options: { values: ["none", "a", "dir/b", "c"] } },
        { name: "strength", value: 1, options: { min: -10, max: 10 } },
        { name: "apply_mode", value: "auto", options: { values: ["auto", "ref", "branch", "fold"] } },
        { name: "extra_loras", value: "[]" },
    ];
    addWidget(type, name, value, callback, options) {
        const w = { type, name, value, callback, options };
        this.widgets.push(w);
        return w;
    }
    removeWidget(w) { this.widgets.splice(this.widgets.indexOf(w), 1); }
    computeSize() { return [320, this.widgets.filter(w => !w.hidden).length * 24]; }
    setSize(size) { this.size = size; }
    setDirtyCanvas() {}
    get(name) { return this.widgets.find(w => w.name === name); }
    edit(name, value) {
        const w = this.get(name);
        w.value = value;
        w.callback?.(value);
    }
}
extension.beforeRegisterNodeDef(LoRANode, { name: "MieTelaAddLoRA" });
const loader = new LoRANode();
loader.onNodeCreated();
assert.deepEqual(loader.widgets.filter(w => !w.hidden).map(w => w.name), ["lora"]);
loader.edit("lora", "a");
loader.edit("lora_2", "dir/b");
loader.edit("strength_2", -10);
loader.edit("apply_mode_2", "ref");
loader.edit("lora_3", "c");
loader.edit("strength_3", 0);
assert.equal(loader.get("lora_4").value, "none");
assert.equal(loader.get("strength_4").hidden, true);
assert.equal(loader.widgets.filter(w => w.serialize !== false).length, 4);
const saved = loader.get("extra_loras").value;
loader.edit("lora_2", "none");
assert.equal(loader.get("strength_2").value, 0);
assert.equal(loader.get("lora_2").value, "c");
assert.equal(loader.get("lora_4"), undefined);
loader.edit("extra_loras", saved); // API import
assert.equal(loader.get("strength_2").value, -10);
loader.edit("lora", "none");
assert.equal(loader.get("apply_mode").value, "ref");
assert.equal(loader.get("lora").value, "dir/b");
loader.get("lora").value = "a";
loader.get("extra_loras").value = JSON.stringify([{ lora: "dir\\b", strength: 0.4 }]);
loader.onConfigure(); // workflow reload across platforms
assert.equal(loader.get("lora_2").value, "dir/b");
loader.inputs.push({ name: "strength", link: 0 });
loader.edit("lora", "none");
assert.equal(loader.get("strength_2").value, 0.4);
assert.equal(loader.get("lora").value, "none");
const ref = JSON.parse(read("../example_workflows/Tela Ref2VA Sampler V2.json"));
const adapters = ref.nodes.filter(n => n.type === "MieTelaAddLoRA");
assert.equal(adapters.length, 1);
assert.deepEqual(adapters[0].widgets_values, Object.values(adapters[0].widgets_values_named));
assert.equal(JSON.parse(adapters[0].widgets_values[3])[0].strength, 0.4);

// The server architecture controls managed actions. A local ARM user can still choose a build.
const builds = { choices: [], external: true, local: true, executable: "tela", reason: "Linux ARM64" };
const runtimeApi = { async fetchApi(url) {
    assert.equal(url, "/mie/tela/check-runtime?action=builds");
    return { ok: true, json: async () => builds };
} };
const element = () => ({
    dataset: {}, innerHTML: "",
    append(child) { this.innerHTML += child.innerHTML; },
    addEventListener() {}, removeAttribute() {}, replaceChildren() {},
    querySelectorAll() {
        return Array.from(this.innerHTML.matchAll(/data-role="([^"]+)"/g), m => ({ ...element(), dataset: {role: m[1]} }));
    },
});
const runtimeScript = read("../js/runtime_status.js").replace(/^import .*;$/gm, "")
    .replace("import.meta.url", JSON.stringify(import.meta.url));
runInNewContext(runtimeScript, {app, api: runtimeApi, document: {createElement: element, head: element()}, URL, AbortSignal});
class RuntimeNode {
    buttons = {};
    addWidget(type, name, value, callback) { return this.buttons[name] = {callback}; }
    addDOMWidget() {}
    computeSize() { return [400, 200]; }
    setSize(size) { this.size = size; }
    setDirtyCanvas() {}
}
extension.beforeRegisterNodeDef(RuntimeNode, {name: "MieTelaCheckRuntime"});
const runtime = new RuntimeNode();
runtime.onNodeCreated();
await new Promise(resolve => setImmediate(resolve));
assert.equal(runtime.telaRollbackButton.disabled, true);
const update = runtime.buttons["Update Tela"];
assert.ok(!update.disabled);
await update.callback();
const panel = runtime.telaRuntimePanel;
assert.ok(panel.managed.hidden && panel.offline.hidden && !panel.custom.hidden);
assert.equal(panel.pick.disabled, false);
assert.equal(panel.pick.textContent, "Choose tela…");
builds.source = "manual";
await update.callback();
assert.equal(panel.disconnect.hidden, false);
builds.local = false;
await update.callback();
assert.ok(panel.pick.disabled && panel.disconnect.disabled);
builds.source = "TELA_EXECUTABLE";
await update.callback();
assert.equal(panel.custom.hidden, true);
console.log("OK", graphs.length, "workflows,", links, "links,", samplers, "V1 samplers");
