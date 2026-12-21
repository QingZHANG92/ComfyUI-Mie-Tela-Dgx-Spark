import { app } from "../../scripts/app.js";

const BATCH_REFERENCES = new Set(["MieTelaIdeogramImage", "MieTelaViggleRemake",
    "MieTelaIdeogramImageV2", "MieTelaViggleRemakeV2", "MieTelaCreateRefMod"]);
const REF2VA_NODES = new Set(["MieTelaRef2VASampler", "MieTelaRef2VAReferences", "MieTelaRef2VAReferencesV2"]);
const REFERENCE_NODES = new Set([...REF2VA_NODES, "MieTelaImage",
    "MieTelaImageV2", ...BATCH_REFERENCES]);
const PICTURE_SOCKET = /^reference_images[.]ref_image_(\d+)$/;
const AUDIO_SOCKET = /^additional_reference_audio[.]audio_(\d+)$/;

const MEDIA_LABELS = {
    reference_video: { empty: "Add Reference Video", connected: "Video 1" },
};

function presentReferences(node) {
    const pictureSlots = [];
    const audioSlots = [];
    for (const input of node.inputs ?? []) {
        if (["reference_images", "additional_reference_audio"].includes(input.name) && input.type === "COMFY_AUTOGROW_V3") {
            input.hidden = true;
            continue;
        }
        const picture = PICTURE_SOCKET.exec(input.name);
        if (picture) {
            pictureSlots.push({ input, index: Number(picture[1]) });
            continue;
        }
        const audio = AUDIO_SOCKET.exec(input.name);
        if (audio || input.name === "reference_audio") {
            audioSlots.push({ input, index: audio ? Number(audio[1]) + 1 : 0 });
            continue;
        }
        const labels = MEDIA_LABELS[input.name];
        if (labels) {
            input.label = input.link == null ? labels.empty : labels.connected;
        }
    }
    pictureSlots.sort((a, b) => a.index - b.index);
    let connectedIndex = 0;
    const prefix = BATCH_REFERENCES.has(node.type) ? "Image Input " : "Picture ";
    for (const { input } of pictureSlots) {
        input.label = input.link == null ? "Add Reference Picture" : prefix + (++connectedIndex);
    }
    audioSlots.sort((a, b) => a.index - b.index);
    // A guide soundtrack can precede these clips in the model's <Audio N> tags.
    const audioLabel = REF2VA_NODES.has(node.type) ? "Reference Audio " : "Audio ";
    let nextAudio = 1;
    const hasAudio = audioSlots.some(({ input }) => input.link != null);
    for (const { input, index } of audioSlots) {
        if (index > 0) input.hidden = !hasAudio;
        input.label = input.link == null ? "Add Reference Audio" : audioLabel + nextAudio++;
    }
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "Mie.TelaRef2VAReferences",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (!REFERENCE_NODES.has(nodeData.name)) return;
        if (nodeData.name === "MieTelaCreateRefMod") {
            const original = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (output) {
                original?.apply(this, arguments);
                const message = output?.text?.[0];
                if (message) app.extensionManager?.toast?.add({
                    severity: "success", summary: "Tela Create RefMod", detail: message, life: 6000,
                });
            };
        }
        for (const hook of ["onNodeCreated", "onConfigure", "onConnectionsChange"]) {
            const original = nodeType.prototype[hook];
            nodeType.prototype[hook] = function (...args) {
                const result = original?.apply(this, args);
                queueMicrotask(() => presentReferences(this));
                return result;
            };
        }
    },
});
