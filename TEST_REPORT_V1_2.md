# Asset Factory V1.2 - validation report

Checked: 2026-09-08. This is a source/control-flow update, not a certified visual
quality result. The reference screenshots and chest were not used as training
data or bundled in the update.

## Executed

**102 automated tests passed:** 93 application tests and 9 isolated installer
safety tests. The suite uses CPU processing and mock SDXL/vision forward calls.
It includes a real local HTTP server / demo queue / process restart test.

Application coverage includes V1.1 regression tests, explicit separate
style/canvas IDs, same-reference combined mode, input validation/path rejection,
all four reference-mode call contracts, both adapter routing choices, loading
only one SDXL pipeline, resetting hooks on a mode switch, short-prompt native
routing, the 75/76-token boundary, negative-prompt overflow, no silent truncation,
profile persistence, missing-model fail-closed behaviour and manifest integrity.

Installer coverage: dry run, backup correctness, runtime/model/.venv preservation,
idempotent reinstall, refusing local edits, corrupt-payload rejection, unchanged
baseline guards, protected/path-traversal/symlink rejection, worker-lock exclusion,
and injected failure rollback of both newly added and overwritten source files.

**Browser DOM interaction check passed**, using installed Chromium with a
FastAPI TestClient bridge and synthetic red/blue images. Tested preset buttons,
one image in both roles, independent style + canvas uploads/submission, switching
to style-only without a canvas, profile save/load, prompt-preview response and
recipe application preserving the subject. No JavaScript page errors occurred.
Browser network navigation is disabled by the environment; this is NOT a live
Windows/Cursor browser test. Actual loopback HTTP is covered by the separate
Python server smoke test.

`node --check` passed. Python 3.11 grammar parsing passed for the project Python
files and updater. Execution environment: Linux / Python 3.13, CPU-only PyTorch
2.10.0. The user's Python 3.11 / Windows runtime is not directly tested here.

## Not verified

- Actual SDXL/CLIP-vision/IP-Adapter forward inference: no downloaded weights/GPU.
- RTX 3060 12 GB peak VRAM or timing, Windows CUDA/offload behaviour, and LoRA
  interactions on the real model.
- Matching the user's reference/Magnific output quality or consistency between
  many object categories.
- Actual Hugging Face tokenizer counts for the example prompt. The preview uses
  the user's installed tokenizers at runtime; test fixtures are labelled mocks.
- Background-removal quality on the user's particular image.

An attempt to install the pinned Diffusers/Transformers packages in this test
environment failed because package-network name resolution was unavailable.
The exact Diffusers 0.36.0 API source/docs were inspected separately. No real
Diffusers import/inference test is claimed. The update itself adds NO dependency
or model download and leaves the user's existing installed versions untouched.

## First real-device acceptance check

Load one permission-cleared chest reference, choose Sandik / referans varyanti,
preview the prompt, and generate one image. Inspect raw PNG before alpha output.
For a new object, switch to Baska obje / yalniz stil rather than reusing a chest
canvas at low denoise. Preserve the generated manifest with each comparison.
