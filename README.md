# Mistral + Gemini + Groq + OpenRouter + LM Studio + Unsloth Studio Prompt Extension

Extension for Forge/Stable Diffusion WebUI that generates prompts from images using current Mistral Large, Medium, Small, and Ministral 3B/8B/14B models, current Gemini Flash/Flash-Lite/Pro models, Groq (`qwen/qwen3.8-27b`), free multimodal OpenRouter models, or local models from LM Studio and Unsloth Studio.

## What It Does

- Uploads multiple images via drag-and-drop or file picker
- Supports direct paste from clipboard
- Shows a custom preview gallery with per-image delete, remove-last, and clear-all actions
- Offers `Stitch mode` below the previews to send all uploaded images as one horizontal image
- Sends text and optional images plus your prompt template to the selected model
- Supports Mistral, Gemini, Groq, OpenRouter, LM Studio, Unsloth Studio, and the current Forge model's text encoder from the same UI
- Refreshes LM Studio and Unsloth Studio model lists from their local servers without restarting WebUI
- Can send a reusable instruction plus a separate source prompt for local text-model prompt improvement
- Lets you append extra text to the generated prompt
- Inserts the result directly into `txt2img` or `img2img` prompt field
- Stores each editable system prompt in a separate UTF-8 `.txt` file in the extension's `presets/` folder

## Requirements

- Forge / Stable Diffusion WebUI with extension support
- Python dependencies available in your WebUI environment:
  - `requests`
  - `Pillow`
- **Mistral API key is required for Mistral models**
- **Gemini API key is required for Gemini models**
- Supported Gemini models are limited to stable models with a standard API free tier at the time of release. Actual quotas depend on your Google AI Studio project, account, and region. Google states that free-tier submissions may be used to improve its products.
- **Groq API key is required for the Groq model**
- Groq free-tier availability and quotas depend on your GroqCloud account. The included `qwen/qwen3.8-27b` model is currently a preview model.
- **LM Studio must be running with its local server enabled for LM Studio models**
- **Unsloth Studio must be running for Unsloth models**
- **OpenRouter API key is required for OpenRouter models**. Free-model availability, quotas, and data policies depend on OpenRouter and the routed provider.

## Setup

1. Place this extension in your Forge extensions directory.
2. Restart WebUI.
3. Open Settings -> `Mistral++`.
4. Set:
   - `Mistral API Key` (required)
   - `Gemini API Key` (required for Gemini models)
   - `Groq API Key` (required for the Groq model)
   - `OpenRouter API Key` (required for OpenRouter models; get one at https://openrouter.ai/settings/keys)
   - `LM Studio API Base` (default: `http://127.0.0.1:1234/v1`)
   - `LM Studio API Key` (optional, only if your local server requires one)
   - `Unsloth Studio API Base` (default `http://127.0.0.1:8888/v1`). Use the address shown in Studio if it runs on a different port.
   - `Unsloth Studio API Key`. Create a **Full access** key in Unsloth Studio under **Settings → API** for model discovery, loading and automatic unloading.
   - Optional image limits:
     - `Max image size sent to model (longest side, px)`
     - `Max JPEG size sent to model (KB)`
5. Apply settings and reload UI if needed.

Forge creates `presets/` automatically when it runs the extension installer. The extension also creates it when its UI first loads after installation or an update and imports existing presets from Forge settings. After import, the presets survive resetting or deleting `config.json`. Forge removes the imported entry from `config.json` the next time it saves settings. Git ignores the preset folder, including its import marker.

Use **Refresh** in Mistral++ to reload the preset list after adding or editing files in `presets/`.
To share presets with ComfyUI LLM++, point the Forge extension's `presets` directory symlink at the ComfyUI extension's `presets` directory. Both editors then use the same files, and changes made in either editor show up after refreshing the other.
Individual file symlinks are also supported. Saving under the same name updates the target file. Renaming creates a new local file and removes the old link. Deleting removes the link.

## How To Use

1. Open the `Mistral++` accordion in `txt2img` or `img2img`.
2. Add images (drag-and-drop, click to select, or `Paste from clipboard`).
   - Enable `Stitch mode` below the previews to combine them left to right. Each image is scaled to the first image's height while keeping its aspect ratio.
3. Choose or edit an initial preset prompt.
4. Optionally paste an existing prompt into `Prompt to improve`.
5. Choose `API mode`, `LMS mode`, `Unsloth mode`, or `CLIP mode`, then choose a model.
   - Entering `LMS mode` or `Unsloth mode` refreshes that server's model list automatically.
   - In Unsloth Studio, enable **Switch model by request** under **Settings → API** so Forge can use a model after it has been unloaded.
   - Settings → Mistral++ → `Auto-unload models after request` releases LM Studio and Unsloth Studio models and the private CLIP worker after generation.
   - Settings → Mistral++ → `Unload only Forge text encoder for CLIP generation` is off by default. Enable it when VRAM is sufficient to keep the rest of Forge's image model loaded.
   - All CLIP generation, including `Current Text Encoder`, uses a private Comfy text backend downloaded into this extension at Forge startup. No separate ComfyUI installation or path configuration is needed. Start Forge without `--skip-install` for the first setup.
   - In CLIP mode, `Current Text Encoder` is first and uses the text encoder file selected for Forge's active model. The remaining choices are text encoder files found by Forge. CLIP generation does not change Forge's selected checkpoint or text encoder.
   - The current-encoder choice resolves a supported encoder file selected in Forge's `VAE / Text Encoder` field. CLIP file choices are loaded through the same private worker.
6. Adjust sampling options (`Temperature`, `Max tokens`, `Top P`) if needed.
7. Optionally enable `Quick mode` to send the result to the current tab's prompt field and start image generation automatically.
8. Click `Get Prompt`.
   - In `CLIP mode`, click `Stop` to terminate a stuck text encoder request and its private worker.
9. With Quick mode off, click `Insert into Prompt` to copy the result to the main prompt field.

## Supported CLIP Text Encoders

- Qwen3VL 4B (Krea 2)
- Qwen3VL 8B (Qwen Image 2.1)
- Qwen3.5 9B (MOSS Image)

These encoders have been tested in `CLIP mode`.

## Notes

- Maximum number of images per request is limited in code (`MAX_IMAGES = 30`).
- Images are automatically downscaled/compressed before upload according to settings.
- If API key is missing, the extension returns an explicit error in output.
- Mistral choices: `mistral-large-2512`, `mistral-medium-latest`, `mistral-small-latest`, `ministral-3b-latest`, `ministral-8b-latest`, and `ministral-14b-latest`. Model access depends on the subscription tier of the Mistral organization associated with the API key.
- Gemini choices: `gemini-3.6-flash`, `gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-2.5-pro`, `gemini-2.5-flash`, and `gemini-2.5-flash-lite`.
- Groq choice: `qwen/qwen3.8-27b`. Requests use non-thinking mode and support up to 3 images per request.
- OpenRouter choices: `inclusionai/ling-3.0-flash-vl:free` and `google/gemma-4-31b-it:free`, supporting text and image input through `/api/v1/chat/completions`.
- LM Studio and Unsloth Studio model lists come from `/v1/models`, and generation uses `/v1/chat/completions`.
- Image input requires a vision-capable local model.
- `Prompt to improve` is appended to the selected preset/instruction before the request is sent.
- Both current and separately selected CLIP choices run in a private worker with Forge's Python and the extension's local Comfy backend; the worker uses Comfy's native `clip.generate`. Forge's selected checkpoint and encoder choice remain unchanged. With the new setting enabled, the extension offloads only Forge's loaded text encoder before CLIP generation; Forge reloads it when needed for image generation. The worker releases GPU weights after each request. Auto-unload also exits the worker and frees the cached encoder; otherwise it stays available for the next request. Generation does not contact an API or LM Studio.
- The private backend downloads source from [ComfyUI](https://github.com/Comfy-Org/ComfyUI) at a pinned commit. Its license is included in the downloaded `.runtime` folder. This setup follows the private-worker approach used by [forge-ai-prompt](https://github.com/dar06051990-oss/forge-ai-prompt).

## License

See [LICENSE.md](LICENSE.md).
