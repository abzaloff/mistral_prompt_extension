(function () {
    "use strict";

    function appRoot() {
        try {
            return window.gradioApp ? gradioApp() : document;
        } catch (_) {
            return document;
        }
    }

    function setGradioValue(field, value) {
        const prototype = field instanceof HTMLTextAreaElement
            ? HTMLTextAreaElement.prototype
            : HTMLInputElement.prototype;
        const setter = Object.getOwnPropertyDescriptor(prototype, "value")?.set;

        if (setter) {
            setter.call(field, value);
        } else {
            field.value = value;
        }
        field.dispatchEvent(new Event("input", {bubbles: true}));
    }

    function insertPrompt(prompt, tab, generate) {
        const app = appRoot();
        const field = app.querySelector(`#${tab}_prompt textarea`);
        if (!field) {
            console.warn(`Mistral++: ${tab} prompt field was not found.`);
            return prompt;
        }

        setGradioValue(field, prompt || "");
        field.dispatchEvent(new Event("change", {bubbles: true}));
        field.focus();

        if (generate) {
            const button = app.querySelector(`#${tab}_generate`);
            if (!button || button.disabled) {
                console.warn(`Mistral++: ${tab} Generate button is unavailable.`);
                return prompt;
            }
            requestAnimationFrame(() => requestAnimationFrame(() => button.click()));
        }
        return prompt;
    }

    window.mistralPromptInsert = (prompt, tab) => insertPrompt(prompt, tab, false);
    window.mistralPromptQuickGenerate = (prompt, enabled, tab) => {
        if (!enabled || typeof prompt !== "string" || !prompt.trim() || /^Error:\s/.test(prompt)) {
            return prompt;
        }
        return insertPrompt(prompt, tab, true);
    };

    function handleGalleryDelete(event) {
        const target = event.target;
        const button = target instanceof Element
            ? target.closest(".mp-delete-btn")
            : null;
        if (!button) {
            return;
        }

        const pipeId = button.dataset.mpDeletePipeId;
        const index = button.dataset.mpDeleteIndex;
        if (!pipeId || index === undefined) {
            return;
        }

        const app = appRoot();
        const pipeContainer = app.getElementById
            ? app.getElementById(pipeId)
            : document.getElementById(pipeId);
        const field = pipeContainer?.querySelector("textarea, input");
        if (!field) {
            return;
        }

        event.preventDefault();
        event.stopPropagation();
        setGradioValue(field, index);
    }

    function setupDeleteHandler() {
        if (window.__mistralPromptDeleteReady) {
            return;
        }

        appRoot().addEventListener("click", handleGalleryDelete, true);
        window.__mistralPromptDeleteReady = true;
    }

    function setupDrop(drop) {
        if (drop.dataset.mpDragReady === "true") {
            return;
        }
        drop.dataset.mpDragReady = "true";

        const prevent = (event) => {
            event.preventDefault();
            event.stopPropagation();
        };
        ["dragenter", "dragover"].forEach((eventName) => {
            drop.addEventListener(eventName, (event) => {
                prevent(event);
                drop.classList.add("dragover");
            });
        });
        ["dragleave", "drop"].forEach((eventName) => {
            drop.addEventListener(eventName, (event) => {
                prevent(event);
                drop.classList.remove("dragover");
            });
        });

        const ensureHeights = () => {
            const boxes = drop.querySelectorAll(".wrap, .file-wrap, .border, .container");
            boxes.forEach((box) => {
                box.style.height = "100%";
                box.style.minHeight = "100%";
            });
        };
        ensureHeights();
        new MutationObserver(ensureHeights).observe(drop, {
            subtree: true,
            childList: true,
            attributes: true,
        });
    }

    function setupDropZones() {
        appRoot().querySelectorAll(".mp-drop").forEach(setupDrop);
    }

    function setupTokenCounter(output) {
        if (output.dataset.mpTokenCounterReady === "true") return;
        output.dataset.mpTokenCounterReady = "true";

        const update = () => {
            const meta = output.querySelector(".progress-text");
            const wrap = meta?.closest(".wrap");
            if (!wrap) return;

            const count = wrap.querySelector(".progress-level-inner")?.textContent?.match(/(\d+)\/(\d+)/);
            const seconds = meta.textContent.match(/\d+(?:\.\d+)?s/)?.[0];
            let counter = wrap.querySelector(".mp-token-counter");
            if (!count || !seconds || wrap.classList.contains("hide")) {
                counter?.remove();
                if (wrap.classList.contains("mp-counter-active")) {
                    wrap.classList.remove("mp-counter-active");
                }
                return;
            }

            if (!counter) {
                counter = document.createElement("span");
                counter.className = "mp-token-counter";
                wrap.append(counter);
            }
            const value = `processing | ${seconds} | ${count[1]}/${count[2]}`;
            if (counter.textContent !== value) counter.textContent = value;
            if (!wrap.classList.contains("mp-counter-active")) wrap.classList.add("mp-counter-active");
        };

        new MutationObserver(update).observe(output, {
            childList: true, characterData: true, attributes: true, subtree: true,
        });
        update();
    }

    function setupTokenCounters() {
        appRoot().querySelectorAll(".mp-model-output").forEach(setupTokenCounter);
    }

    onUiLoaded(() => {
        setupDeleteHandler();
        setupDropZones();
        setupTokenCounters();
    });
    onAfterUiUpdate(() => {
        setupDropZones();
        setupTokenCounters();
    });
})();
