# V1.1 test report

Executed on the supplied V1 source plus this update, 2026-09-08.

## Automated tests

Command: `python -m pytest -q`

Result: **62 passed in 7.12 seconds**.

Includes prior queue/approval/export/locking/hash/HTTP smoke tests, updated
mock pipeline contract, and new tests for:

- long prompt acceptance and limits, two-encoder chunk padding, no token loss,
  pooled conditioning shapes and finite values with real CPU PyTorch and fake
  CLIP encoders/tokenizers;
- original V1 default compatibility; transparent vs opaque output handling;
- reference-image upload, rights assertion, canonical PNG/hash, bad input,
  tampering, body-size and cross-origin gates;
- saved art profile persistence; theme/palette propagation into rule-based plans;
- separate img2img vs style call arguments and style-block scale routing;
- local safetensors/vision loading before CPU-offload setup, with mocked loaders;
- explicit license acceptance and reference-model manifest verification.

The existing real localhost HTTP smoke test starts a DEMO server, sends a job,
checks PNGs and approval restrictions, restarts the server and confirms database
persistence. This does not use SDXL.

`node --check asset_factory/static/app.js`: passed.
`python -m compileall -q asset_factory`: passed.

## Browser checks

System Chromium + Playwright: offline DOM/UI checks with a Python bridge to
FastAPI TestClient passed with no JavaScript runtime errors. Checked long-text
field, prompt preview, art profile save/load, reference upload controls,
DEMO queue, opaque-output labels and mobile horizontal overflow.

A real browser-to-localhost end-to-end navigation was blocked by this
container's Chromium administrator policy. The offline DOM bridge is NOT a
substitute for a real user-browser network test. No browser policy was changed.

## Not verified here

No real SDXL / CLIP / IP-Adapter model weights were loaded. No CUDA GPU is
available. The container has CPU PyTorch 2.10.0; pinned Diffusers/Transformers
could not be installed here because package-index network access failed.

Therefore actual Diffusers 0.36.0 GPU execution, the newly added reference-model
download command against the live repositories, VRAM usage/speed on RTX 3060,
Windows GPU runtime behavior, and aesthetic/style consistency remain untested.
Interface contracts were checked against official versioned docs and tested
with mocks; this is not a claim that actual generated art has been validated.

Tests ran under Linux / Python 3.13; the target user's environment is Windows /
Python 3.11. The update adds no third-party Python dependency to the target.

## Updater checks (additional to the 62 pytest cases)

Executed APPLY_UPDATE.py on a fresh extraction of the supplied original ZIP.
All installed payload hashes matched the update manifest. Existing sentinel
files under models/, data/ and .venv/ were unchanged, and code backups existed.
A second application reported already up to date. A deliberately edited source
file caused the updater to stop without overwriting it. These installer checks
ran on Linux; the native Windows lock branch was not executed here.
