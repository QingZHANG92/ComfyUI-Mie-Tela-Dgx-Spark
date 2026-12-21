import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const TYPES = new Map([
    ["MieTelaAddLoRA", ["lora", "LoRA", "apply_mode", "auto"]],
    ["MieTelaRefModOptions", ["refmod", "RefMod", "copies", 1]],
]);
const canonical = name => name.replaceAll("\\", "/");

// Only the files selected here are known before execution. The count describes
// their contents, independent of strength, copies and upstream options.
function fileSummary(node) {
    const kinds = ["image", "audio", "video"];
    let selected = [], loading = new Map();
    function draw(ctx, _node, width, y) {
        const totals = [0, 0, 0];
        let complete = true;
        ctx.save();
        ctx.translate(12, y + 1);
        const span = width - 24;
        ctx.font = span < 270 ? "11px sans-serif" : "12px sans-serif";
        ctx.textBaseline = "middle";
        const line = (i, title, values, color) => {
            const top = i * 20;
            ctx.fillStyle = color;
            ctx.textAlign = "left";
            ctx.fillText(title, 6, top + 10);
            ctx.textAlign = "center";
            values.forEach((text, j) => ctx.fillText(text, span * (0.40 + 0.235 * j), top + 10));
        };
        const ink = globalThis.LiteGraph?.WIDGET_TEXT_COLOR ?? "#ddd";
        ctx.fillStyle = "rgba(105,155,160,.16)";
        ctx.fillRect(0, 0, span, 20);
        if (selected.length === 1) {
            const counts = loading.get(selected[0].name);
            ctx.fillStyle = ink;
            ctx.textAlign = "center";
            if (Array.isArray(counts)) {
                ["Picture", "Audio", "Video"].forEach((label, j) =>
                    ctx.fillText(label + " × " + counts[j], span * (j + 0.5) / 3, 10));
            } else {
                ctx.fillText(status(selected[0].name, counts), span / 2, 10);
            }
            ctx.restore();
            return;
        }
        line(0, "Files", ["Picture", "Audio", "Video"], ink);
        selected.forEach(({index, name}, i) => {
            const counts = loading.get(name);
            if (!Array.isArray(counts)) complete = false;
            const title = "RefMod " + (index + 1);
            if (Array.isArray(counts)) {
                counts.forEach((n, j) => totals[j] += n);
                line(i + 1, title, counts, ink);
            } else {
                line(i + 1, title, ["", status(name, counts)], ink);
            }
        });
        ctx.fillStyle = "rgba(105,155,160,.10)";
        ctx.fillRect(0, (selected.length + 1) * 20, span, 20);
        line(selected.length + 1, "Total", complete ? totals : ["–", "–", "–"], ink);
        ctx.restore();
    }
    function status(name, counts) {
        return name === null ? "Linked input" : counts === null ? "Unavailable" : "Reading…";
    }
    const summary = {
        type: "mie_refmod_summary", name: "refmod_summary", serialize: false, options: { serialize: false },
        computeSize: () => [250, selected.length > 1 ? 42 + selected.length * 20 : 22],
        draw,
    };
    async function read(name, pending) {
        let counts = null;
        try {
            const response = await api.fetchApi("/mie/tela/refmod-info?file=" + encodeURIComponent(name));
            const data = response.ok && await response.json();
            if (data && kinds.every(k => Number.isInteger(data[k]) && data[k] >= 0))
                counts = kinds.map(k => data[k]);
        } catch { /* Metadata is optional and must never block workflow execution. */ }
        if (loading.get(name) !== pending) return;
        loading.set(name, counts);
        node.setDirtyCanvas(true, false);
    }
    return (rows, linked, reload) => {
        selected = rows.map((r, index) => ({ index, name: !index && linked ? null : r.refmod.value }))
            .filter(r => r.name === null || (r.name && r.name !== "none"));
        const active = new Set(selected.map(r => r.name).filter(Boolean));
        for (const name of loading.keys()) if (reload || !active.has(name)) loading.delete(name);
        for (const name of active) {
            if (loading.has(name)) continue;
            const pending = Symbol();
            loading.set(name, pending);
            read(name, pending);
        }
        if (node.widgets.includes(summary) && (!selected.length || node.widgets.at(-1) !== summary))
            node.removeWidget(summary);
        if (selected.length && !node.widgets.includes(summary)) node.addCustomWidget(summary);
    };
}

// Preserve the original widgets and input sockets. Only the extra rows use
// the optional JSON field, shared by GUI saves and API prompts.
function setupRows(node, [file, label, control, initial]) {
    const widget = name => node.widgets.find(w => w.name === name);
    const first = { [file]: widget(file), strength: widget("strength"), [control]: widget(control) };
    const data = widget("extra_" + file + "s");
    if (!data || Object.values(first).some(w => !w)) return;
    data.hidden = true;
    const rows = [first];
    const linked = name => node.inputs?.some(p => p.name === name && p.link != null);
    const files = () => first[file].options.values;
    const summary = file === "refmod" && node.addCustomWidget ? fileSummary(node) : null;

    function append() {
        const i = rows.length + 1;
        const add = (kind, name, value, options) => {
            const w = node.addWidget(kind, name + "_" + i, value, () => edited(row), {
                ...options, serialize: false,
            });
            w.serialize = false;
            return w;
        };
        const row = {
            [file]: add("combo", file, "none", { values: files() }),
            strength: add("number", "strength", 1, { ...first.strength.options }),
            [control]: add(control === "copies" ? "number" : "combo", control, initial, first[control].options),
        };
        rows.push(row);
    }

    function fill(row, values) {
        row[file].value = values?.[file] ?? "none";
        row.strength.value = values?.strength ?? 1;
        row[control].value = values?.[control] ?? initial;
    }

    function values(row) {
        return { [file]: row[file].value, strength: row.strength.value, [control]: row[control].value };
    }

    function refresh(shrink = false, reload = false) {
        const active = row => row[file].value !== "none" || (row === first && linked(file));
        if (rows.length === 2 && !active(first) && !active(rows[1])) {
            dropLast();
            shrink = true;
        }
        if (active(rows.at(-1))) append();
        for (const [i, row] of rows.entries()) {
            row[file].label = label + " " + (i + 1);
            if (i) row[file].options.values = files();
            row.strength.label = "strength " + (i + 1);
            row[control].label = control + " " + (i + 1);
            row.strength.hidden = !active(row) && !(i === 0 && linked("strength"));
            row[control].hidden = !active(row) && !(i === 0 && linked(control));
        }
        summary?.(rows, linked(file), reload);
        const height = node.computeSize()[1];
        node.setSize([node.size[0], shrink ? height : Math.max(node.size[1], height)]);
        node.setDirtyCanvas(true, true);
    }

    function dropLast() {
        const last = rows.pop();
        for (const w of Object.values(last)) node.removeWidget(w);
    }

    function edited(row) {
        const index = rows.indexOf(row);
        if (index < 0) return;
        const remove = row[file].value === "none" && index < rows.length - 1 &&
            (index > 0 || !Object.keys(first).some(linked));
        if (remove) {
            for (let i = index; i + 1 < rows.length; i++) fill(rows[i], values(rows[i+1]));
            dropLast();
        }
        refresh(remove);
        data.value = JSON.stringify(rows.slice(1, -1).map(values));
    }

    const callback = first[file].callback;
    first[file].callback = function (...args) {
        const result = callback?.apply(this, args);
        edited(first);
        return result;
    };

    function restore() {
        let saved;
        try { saved = JSON.parse(data.value || "[]"); }
        catch { return; } // Leave invalid data for the backend to report.
        if (!Array.isArray(saved) || saved.some(r => typeof r?.[file] !== "string")) return;
        const selected = saved.filter(r => r[file] !== "none");
        while (rows.length > selected.length + 1) dropLast();
        const names = new Map(selected.length ? files().map(name => [canonical(name), name]) : []);
        selected.forEach((item, i) => {
            if (!rows[i+1]) append();
            fill(rows[i+1], { ...item, [file]: names.get(canonical(item[file])) ?? item[file] });
        });
        refresh(false, true);
    }
    // API imports set each widget via its callback, bypassing onConfigure.
    const dataCallback = data.callback;
    data.callback = function (...args) {
        const result = dataCallback?.apply(this, args);
        restore();
        return result;
    };
    const configure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configure?.apply(this, args);
        restore();
        // During connection restoration the empty row may briefly show its
        // controls. Keep the saved height unless the final contents need more.
        const height = args[0]?.size?.[1];
        if (summary && Number.isFinite(height)) node.setSize([node.size[0], Math.max(height, node.computeSize()[1])]);
        return result;
    };
    const connections = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const result = connections?.apply(this, args);
        if (args[0] === 1) refresh();
        return result;
    };
    refresh(true);
}

app.registerExtension({
    name: "Mie.TelaLoRARows",
    beforeRegisterNodeDef(nodeType, nodeData) {
        const config = TYPES.get(nodeData.name);
        if (!config) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            setupRows(this, config);
            return result;
        };
    },
});
