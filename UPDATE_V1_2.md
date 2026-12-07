# Asset Factory V1.2 - Mobile Casual Prop

This update is for the supplied V1.1 project. It preserves the current dependency
versions, SDXL weights, reference-model weights, .venv, database, references,
profiles and generated assets. It does not train a LoRA or promise reference-level
quality for every prompt.

## New controls

- `style=mobile_casual_prop_v1`: a compact, subject-first recipe with chunky forms,
  dark outlines, saturated color, smooth painted volume and broad highlights.
  No wood/chest/metal materials are baked into every subject.
- `reference_mode=style_and_shape`: one SDXL img2img pipeline receives both the
  initial canvas (`image`) and the style reference (`ip_adapter_image`). This is
  not two full SDXL pipelines loaded simultaneously.
- `reference_id`: the style image in combined mode. `content_reference_id`: the
  initial canvas. Both are checked library IDs, not paths or URLs. They can be
  equal only when the caller/UI explicitly chooses that.
- `reference_routing=style_only|full`: the V1.1 style-up-block routing remains the
  default. Full routing is available for stronger reference guidance; it may also
  transfer reference CONTENT. It is not a pure-style guarantee.
- `prompt_encoding=auto|native|chunked`: Auto uses the normal pipeline string
  interface when all positive/negative token sequences fit 75 content tokens.
  Native stops with an explicit error above that limit. Chunked preserves the
  V1.1 long-prompt heuristic, with an explicit metadata warning. No silent
  truncation; the max-chunk limit still applies. Theme/style/palette count too.
- Art profiles persist the two reference roles, routing and encoding.
- Completed jobs expose Ham PNG and Manifest JSON for diagnosis.

## First comparison in the dashboard

1. Click **Sandik / referans varyanti**.
2. Upload/select a single chest image you have permission to use; confirm its
   source/rights honestly. The update does NOT include the example chest or
   competitor screenshots, and does not claim their rights are cleared.
3. This explicitly selects the same image for style AND canvas, full routing,
   0.65 adapter scale, 0.30 img2img strength, 32 steps, guidance 6.5, 1024 square,
   transparent-prop output, Auto prompt encoding. These are starting settings,
   not empirically optimized values for the user's GPU/image.
4. Preview the prompt, then submit ONE job. Compare the raw PNG with the keyed PNG.

To generate a DIFFERENT object, click **Baska obje / yalniz stil** and write its
subject. That removes the img2img canvas from the request; a low-denoise chest
canvas is not a suitable general-purpose template for keys, swords, etc.
For a separate layout sketch, use combined mode, uncheck the same-image box,
and choose a separate canvas. Style transfer is not perfect content isolation.

## Installed-model requirement

Text-only and img2img use your existing SDXL. Style and combined modes use the
SAME IP-Adapter Plus SDXL and vision encoder downloaded for V1.1. No new weights
or packages are introduced. When these optional files are absent, the request
fails with a preparation message; it does NOT silently ignore the reference.
After reviewing/accepting model terms, prepare them with:

```powershell
.\.venv\Scripts\python.exe -m asset_factory prepare-reference-model --accept-model-license
```

## Install

Stop the running server with Ctrl+C. Extract this update ZIP anywhere. In the
project terminal run its updater with the project's virtual-environment Python:

```powershell
.\.venv\Scripts\python.exe PATH_TO_EXTRACTED_UPDATE\APPLY_UPDATE.py --project .
```

The folder containing `requirements-ai.txt` is the project, NOT its nested
`asset_factory` Python module. The updater checks source hashes, refuses local
changes/incompatible baselines, backs up changed code under `_code_backups`,
locks the normal data directory and rolls back already-written files on failure.
Use `--data-dir` when your running worker uses a custom data directory. There is
no force-overwrite flag. `--dry-run` validates without changing files.
The updater is file-atomic, not a filesystem transaction against power loss;
backups remain available if the operating system is interrupted mid-update.

Start as before:

```powershell
.\.venv\Scripts\python.exe -m asset_factory serve --backend sdxl --offload model
```

Open `http://127.0.0.1:7860` in the browser, then Ctrl+F5. The heading reads V1.2;
package/API version is 0.3.0. Existing jobs are still readable. New generation
uses template art-direction-1.2 and manifest schema 3; prior seeds are not
promised to reproduce the same pixels after these prompt-path changes.

## Boundaries

There is no new trained mobile-game checkpoint, LoRA trainer, ControlNet,
creative upscaler, learned segmentation, or automatic aesthetic evaluation.
The background remover is still the existing flat-background method. Full
silhouette/clean background must be inspected. Alpha output is postprocessing,
not native transparent SDXL generation. Only one pipeline is active; switching
reference modes can reload from local disk and takes time. CUDA/RTX 3060 output
quality and peak memory are NOT validated in this environment.

## Primary API references (checked 2026-09-08)

- Diffusers 0.36.0 IP-Adapter and style/full layer controls:
  https://huggingface.co/docs/diffusers/v0.36.0/en/using-diffusers/ip_adapter
- Exact img2img class supports `image`, `ip_adapter_image`, native prompts and
  embeddings, and CPU offload component order:
  https://raw.githubusercontent.com/huggingface/diffusers/v0.36.0/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_img2img.py
- Memory/offload caveats:
  https://huggingface.co/docs/diffusers/v0.36.0/en/optimization/memory
- Existing SDXL image-to-image guidance:
  https://huggingface.co/docs/diffusers/v0.36.0/en/using-diffusers/sdxl

These references establish API contracts, not the visual quality of this patch.
