import { app } from "../../scripts/app.js";

// The API keeps picture order in a single field, including skipped pictures.
// A single IMAGE socket can supply a batch of arbitrary length.
function setupPins(node) {
    const data = node.widgets.find(w => w.name === "pins");
    const knots = node.widgets.find(w => w.name === "knots");
    if (!data || !knots) return;
    data.hidden = true;
    const rows = [];
    function add(type, name, value, callback, options = {}) {
        const w = node.addWidget(type, name, value, callback, { ...options, serialize: false });
        w.serialize = false;
        return w;
    }
    const count = add("number", "Picture Count", 0, value => {
        resize(Math.min(100, Math.max(0, Math.round(value) || 0)));
        save();
    }, { min: 0, max: 100, precision: 0, step: 10, step2: 1 });
    count.tooltip = "0 disables pins. Count pictures in batch order up to the last one to pin. 0 关闭钉帧，按批次顺序展开到要钉的最后一张图。";

    function resize(n) {
        count.value = n;
        while (rows.length > n) {
            const row = rows.pop();
            node.removeWidget(row.pin);
            node.removeWidget(row.frame);
        }
        while (rows.length < n) {
            const i = rows.length + 1;
            const pin = add("toggle", "Pin Picture " + i, false, save);
            const frame = add("number", "Frame " + i, 0, save,
                { min: 0, max: 999999, precision: 0, step: 10, step2: 1 });
            rows.push({ pin, frame });
        }
    }
    function refresh() {
        for (const row of rows) row.frame.hidden = !row.pin.value;
        node.setSize([node.size[0], node.computeSize()[1]]);
        node.setDirtyCanvas(true, true);
    }
    function save() {
        const values = rows.map(({ pin, frame }) => pin.value ? String(Math.round(frame.value)) : "none");
        data.value = values.join(",");
        refresh();
    }
    function restore() {
        // Only expose the old advanced schedule if a workflow actually stored one.
        knots.hidden = !knots.value;
        const values = String(data.value ?? "").trim().split(/[,\s]+/).filter(Boolean);
        // Keep very large legacy batch lists editable without creating hundreds of widgets.
        data.hidden = values.length <= 100;
        count.hidden = !data.hidden;
        if (count.hidden) {
            resize(0);
            return;
        }
        resize(values.length);
        rows.forEach(({ pin, frame }, i) => {
            pin.value = /^\d+$/.test(values[i]);
            frame.value = pin.value ? Number(values[i]) : 0;
        });
        refresh();
    }
    const configure = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configure?.apply(this, args);
        restore();
        return result;
    };
    restore();
}

app.registerExtension({
    name: "Mie.TelaVigglePins",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MieTelaViggleOptions") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const result = created?.apply(this, args);
            setupPins(this);
            return result;
        };
    },
});
