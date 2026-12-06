const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

let counter = null;
let observerUpdate;
let removedClasses = 0;
const classes = new Set();
const wrap = {
    classList: {
        contains: (name) => classes.has(name),
        add: (name) => classes.add(name),
        remove: (name) => { removedClasses += 1; classes.delete(name); },
    },
    querySelector: (selector) => selector === ".progress-level-inner" ? detail : counter,
    append: (element) => { counter = element; },
};
const detail = {textContent: ""};
const meta = {textContent: "processing | 4.4s", closest: () => wrap};
const output = {
    dataset: {},
    querySelector: (selector) => selector === ".progress-text" ? meta : null,
};
const app = {
    addEventListener() {},
    querySelectorAll: (selector) => selector === ".mp-model-output" ? [output] : [],
};
let onLoaded;
const context = {
    window: {gradioApp: () => app},
    document: {
        createElement: () => ({textContent: "", remove() { counter = null; }}),
    },
    gradioApp: () => app,
    MutationObserver: class {
        constructor(update) { observerUpdate = update; }
        observe() {}
    },
    onUiLoaded: (callback) => { onLoaded = callback; },
    onAfterUiUpdate() {},
};
const source = fs.readFileSync(path.join(__dirname, "../javascript/mistral_prompt.js"), "utf8");
vm.runInNewContext(source, context);
onLoaded();
assert.equal(removedClasses, 0, "idle status must not trigger observer mutations");

detail.textContent = "78/4096 - 1.9%";
observerUpdate();
assert.equal(counter.textContent, "processing | 4.4s | 78/4096");
meta.textContent = "78/4.1k | 4.5s";
observerUpdate();
assert.equal(counter.textContent, "processing | 4.5s | 78/4096");

classes.add("hide");
observerUpdate();
assert.equal(counter, null);
assert.equal(removedClasses, 1);
console.log("Token status behavior passed");
