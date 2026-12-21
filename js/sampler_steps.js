import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const SAMPLERS = new Set(["MieTelaFL2VASampler", "MieTelaRef2VASampler"]);
const V2_SAMPLERS = new Set(["MieTelaFL2VASamplerV2", "MieTelaRef2VASamplerV2", "MieTelaSegmentSamplerV1"]);
const TELA_WEIGHT_NODES = new Set([
    "MieTelaIdeogramImage", "MieTelaViggleRemake", "MieTelaCreateRefMod",
    "MieTelaIdeogramOptions", "MieTelaViggleOptions", "MieTelaH3ImageOptions",
    ...SAMPLERS, "MieTelaH3Sampler", "MieTelaPikaLatent", "MieTelaRefineLatent",
    "MieTelaRender", "MieTelaAddLoRA", "MieTelaRefModOptions", "MieTelaH3Models", "MieTelaImage", "MieTelaRefVSRSettings",
]);
const TELA_WEIGHTS = new Set(["checkpoint", "text_encoder", "plato_key", "video_vae", "audio_vae", "image_vae", "vae", "lora", "refmod", "upscale_model"]);
const PREVIEW_CONTROLS = ["preview_interval", "preview_size", "preview_frames", "preview_fps", "preview_decoder"];
const previewPanels = new WeakMap();
const canonicalPath = (value) => value.replaceAll(String.fromCharCode(92), "/");
const LEGACY_CONTROLS = [
    "start_from", "video_shift", "checkpoint", "prompt", "sampler", "steps", "denoise", "seed",
    "control_after_generate", "vram_budget",
];
const CONTROLS = [
    "checkpoint", "text_encoder", "video_vae", "audio_vae", "start_from", "sampler", "steps",
    "denoise", "seed", "control_after_generate", "vram_budget", "video_shift", "prompt",
];
const WEIGHT_PLACEHOLDERS = {
    text_encoder: "(select a text encoder file)",
    video_vae: "(select a VAE file)",
    audio_vae: "(select a VAE file)",
};

function previewNode(id) {
    let graph = app.graph;
    let node;
    for (const part of String(id).split(":")) {
        node = graph?.getNodeById(Number(part));
        graph = node?.subgraph;
    }
    return node;
}

app.registerExtension({
    name: "Mie.TelaSamplerSteps",
    setup() {
        const visiblePanels = new Set();
        api.addEventListener("execution_start", () => {
            for (const panel of visiblePanels) {
                panel.widget.hidden = true;
                panel.image.removeAttribute("src");
            }
            visiblePanels.clear();
        });
        api.addEventListener("mie_tela_live_preview", ({ detail }) => {
            const node = previewNode(detail.node_id);
            if (node?.type !== "MieTelaImageV2" && !V2_SAMPLERS.has(node?.type) &&
                (!SAMPLERS.has(node?.type) || !node.widgets?.find(w => w.name === "live_preview")?.value)) return;
            if (detail.mime !== "image/webp" && detail.mime !== "image/jpeg") return;
            let panel = previewPanels.get(node);
            if (!panel) {
                const image = document.createElement("img");
                image.alt = "Tela live sampling preview";
                image.style.cssText = "width:100%;height:100%;object-fit:contain;min-height:144px;background:#151515";
                const widget = node.addDOMWidget("tela_live_media", "tela_preview", image, { serialize: false });
                panel = { image, widget };
                previewPanels.set(node, panel);
            }
            panel.widget.hidden = false;
            panel.image.src = `data:${detail.mime};base64,${detail.data}`;
            visiblePanels.add(panel);
            node.setSize([node.size[0], Math.max(node.size[1], node.computeSize()[1])]);
            node.setDirtyCanvas(true, true);
        });
    },
    loadedGraphNode(node) {
        if (node.type !== "MieTelaRuntimeSettings" && !SAMPLERS.has(node.type)) return;
        const policy = node.widgets?.find(w => w.name === "residency_policy");
        if (policy?.value === "Follow Server Default") policy.value = "Automatic";
    },
    afterConfigureGraph() {
        const nodes = app.graph?._nodes ?? [];
        if (!nodes.some((node) => TELA_WEIGHT_NODES.has(node.type))) return;

        for (const node of nodes) {
            const isTela = TELA_WEIGHT_NODES.has(node.type);
            if (!isTela && node.type !== "LatentUpscaleModelLoader") continue;
            for (const widget of node.widgets ?? []) {
                if (isTela ? !TELA_WEIGHTS.has(widget.name) : widget.name !== "model_name") continue;
                const options = widget.options?.values;
                const value = widget.value;
                if (typeof value !== "string" || !Array.isArray(options) || options.includes(value)) continue;
                const wanted = canonicalPath(value);
                const matches = options.filter((option) => typeof option === "string" && canonicalPath(option) === wanted);
                if (matches.length === 1) widget.value = matches[0];
            }
        }
    },
    beforeConfigureGraph(graphData) {
        for (const node of graphData.nodes ?? []) {
            if (node.type === "MieTelaImage") {
                const values = node.widgets_values;
                // Older graphs stored width at index 4 and either omitted Video VAE or put it last.
                if (Array.isArray(values) && typeof values[4] === "number") {
                    const [video] = values.splice(11, 1);
                    values.splice(3, 0, video ?? "auto");
                }
                continue;
            }
            if (!SAMPLERS.has(node.type) || !Array.isArray(node.widgets_values)) continue;
            const budgetSlot = CONTROLS.indexOf("vram_budget");
            if (typeof node.widgets_values[budgetSlot] === "number") {
                // These graphs saved Video Shift and Prompt before the optional budget.
                const [budget] = node.widgets_values.splice(budgetSlot + 2, 1);
                node.widgets_values.splice(budgetSlot, 0, budget ?? "auto");
            }
            if (!["empty latent", "input latent"].includes(node.widgets_values[0])) continue;

            // The earliest weight widgets stored Text Encoder ahead of the two optional VAEs.
            const textSlot = node.inputs?.findIndex((slot) => slot.name === "text_encoder") ?? -1;
            const videoSlot = node.inputs?.findIndex((slot) => slot.name === "video_vae") ?? -1;
            const weights = textSlot >= 0 && videoSlot > textSlot
                ? ["text_encoder", "video_vae", "audio_vae"]
                : ["video_vae", "audio_vae", "text_encoder"];
            const previousOrder = [...LEGACY_CONTROLS, ...weights];
            const values = Object.fromEntries(previousOrder.map((name, index) => [name, node.widgets_values[index]]));
            for (const [name, placeholder] of Object.entries(WEIGHT_PLACEHOLDERS)) {
                if (values[name] == null || values[name] === "auto") values[name] = placeholder;
            }
            node.widgets_values = CONTROLS.map((name) => values[name]);
            if (node.widgets_values_named) node.widgets_values_named = values;
        }
    },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (["MieTelaNativeUpscaleSettings", "MieTelaSpectralSettings"].includes(nodeData.name)) {
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function (...args) {
                const result = created?.apply(this, args);
                const mode = this.widgets?.find(w => w.name === "mode");
                if (!mode) return result;
                const sync = () => {
                    const split = mode.value === "M+N";
                    for (const widget of this.widgets) {
                        // Keep widgets in serialization order, even when inactive.
                        if (["delta", "min_scale"].includes(widget.name)) widget.hidden = !["on", "speed"].includes(mode.value);
                        if (widget.name === "fixed_schedule") widget.hidden = !["fixed", "speed fixed"].includes(mode.value);
                        if (["low_res_steps", "high_res_steps", "split_sigma"].includes(widget.name)) widget.hidden = !split;
                        if (widget.name === "refine_denoise") widget.hidden = mode.value !== "denoise";
                        if (["scale", "upscale_model"].includes(widget.name)) widget.hidden = mode.value === "off";
                    }
                    this.setSize([this.size[0], Math.max(this.size[1], this.computeSize()[1])]);
                    this.setDirtyCanvas?.(true, true);
                };
                const callback = mode.callback;
                mode.callback = function (...values) {
                    const value = callback?.apply(this, values);
                    sync();
                    return value;
                };
                const configure = this.onConfigure;
                this.onConfigure = function (...config) {
                    const value = configure?.apply(this, config);
                    sync();
                    return value;
                };
                sync();
                return result;
            };
            return;
        }
        if (nodeData.name === "MieTelaImage") {
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function (...args) {
                const result = created?.apply(this, args);
                // ComfyUI can move optional widgets behind all required widgets.
                const video = this.widgets?.findIndex(w => w.name === "video_vae");
                const image = this.widgets?.findIndex(w => w.name === "image_vae");
                if (image >= 0 && video > image + 1) {
                    const [widget] = this.widgets.splice(video, 1);
                    this.widgets.splice(image + 1, 0, widget);
                }
                return result;
            };
            return;
        }
        if (!SAMPLERS.has(nodeData.name) && !V2_SAMPLERS.has(nodeData.name) &&
            nodeData.name !== "MieTelaPreviewSettings") return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = onNodeCreated?.apply(this, args);
            // Some ComfyUI frontends append optional widgets after required ones.
            // Keep the saved widget order while allowing API prompts to omit the budget.
            const budgetIndex = this.widgets?.findIndex((widget) => widget.name === "vram_budget");
            const shiftIndex = this.widgets?.findIndex((widget) => widget.name === "video_shift");
            if (shiftIndex >= 0 && budgetIndex > shiftIndex) {
                const [budget] = this.widgets.splice(budgetIndex, 1);
                this.widgets.splice(shiftIndex, 0, budget);
            }
            const sampler = this.widgets?.find((widget) => widget.name === "sampler");
            const steps = this.widgets?.find((widget) => widget.name === "steps");
            const denoise = this.widgets?.find((widget) => widget.name === "denoise");
            const livePreview = this.widgets?.find((widget) => widget.name === "live_preview");
            const previewFrames = this.widgets?.find((widget) => widget.name === "preview_frames");
            const syncPreview = () => {
                if (!livePreview) return;
                const enabled = Boolean(livePreview?.value);
                const animated = Number(previewFrames?.value) > 1;
                for (const widget of this.widgets) {
                    if (PREVIEW_CONTROLS.includes(widget.name)) {
                        widget.hidden = !enabled || (widget.name === "preview_fps" && !animated);
                    }
                }
                const panel = previewPanels.get(this);
                if (!enabled && panel) {
                    panel.widget.hidden = true;
                    panel.image.removeAttribute("src");
                }
                this.setSize([this.size[0], Math.max(this.size[1], this.computeSize()[1])]);
                this.setDirtyCanvas?.(true, true);
            };
            for (const widget of [livePreview, previewFrames]) {
                if (!widget) continue;
                const callback = widget.callback;
                widget.callback = function (...values) {
                    const callbackResult = callback?.apply(this, values);
                    syncPreview();
                    return callbackResult;
                };
            }

            const syncSteps = () => {
                if (!sampler || !steps) return;
                const fixed = sampler.value === "pika_6";
                if (fixed) {
                    steps.value = 6;
                    if (denoise) denoise.value = 1.0;
                }
                steps.disabled = fixed;
                if (denoise) denoise.disabled = fixed;
                this.setDirtyCanvas?.(true, true);
            };

            if (sampler && steps) {
                const onSamplerChange = sampler.callback;
                sampler.callback = function (...values) {
                    const callbackResult = onSamplerChange?.apply(this, values);
                    syncSteps();
                    return callbackResult;
                };
            }

            const onConfigure = this.onConfigure;
            this.onConfigure = function (...config) {
                const configureResult = onConfigure?.apply(this, config);
                syncSteps();
                syncPreview();
                return configureResult;
            };
            syncSteps();
            syncPreview();
            return result;
        };
    },
});
