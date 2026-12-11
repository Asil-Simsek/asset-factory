# Asset Factory

A local, offline-capable generator for 2D mobile-game assets (props and icons), built on **Stable Diffusion XL**. It runs entirely on your own machine: no paid AI API, no cloud service, no automatic publishing. Generation is queued, quality-checked and reviewed by a human before anything is exported.

The pipeline targets a single consumer GPU (RTX 3060 12 GB) and is driven from a small web dashboard.

## Screenshots

The screenshots were taken in demo mode, so the images are geometric test shapes rather than SDXL output.

![Dashboard with the generation queue and the new asset form](01-dashboard.png)

| Human review | Style training page |
| --- | --- |
| <img src="02-review.png" alt="Review panel with QA result, checklist and approve or reject buttons" width="360"> | <img src="03-training.png" alt="Training page for dataset preparation" width="560"> |

## Highlights

- **Local SDXL inference** with `diffusers`: SDXL Base 1.0, fp16 safetensors, model CPU offload.
- **Durable job queue** backed by SQLite: one worker per data directory, retries (at most two attempts), recovery after a crash or restart.
- **Art direction per game:** style, theme and palette are saved as a profile and reapplied to every job.
- **Reference images:** style transfer through IP-Adapter, or composition from a sketch through img2img. References are stored with source, licence note and hashes.
- **Long prompts:** prompts are split into CLIP-sized chunks and combined, with an explicit error instead of silent truncation. A token checker runs locally without loading the GPU model.
- **Automatic QA:** flat-background separation, technical QA checks, 64 / 128 / 256 / 512 px RGBA PNG output, and near-duplicate detection (dHash plus colour similarity).
- **Human in the loop:** review checklist, event log, and ZIP export of approved assets only.
- **Provenance:** model hashes, pinned model revision, seed, prompt and runtime metadata are stored with every result.
- **Local LoRA training** (V1.3): dataset manifest with licence tracking, latent caching, a trainer and an evaluation step, driven from a `/training` page.
- **No build step:** the dashboard is plain HTML, CSS and JavaScript served by the API.

## Architecture

```
Browser dashboard (HTML / CSS / JS)
        |
   FastAPI  (api.py, schema.py)
        |
   SQLite job store  (store.py)  <-- single worker with file lock (worker.py, locking.py)
        |
   Backend  (backends.py)
     |- demo  : no model, exercises the whole queue
     |- sdxl  : diffusers pipeline + optional IP-Adapter / img2img
        |
   Imaging and QA  (imaging.py)  ->  review  ->  ZIP export
```

| Module | Purpose |
| --- | --- |
| `asset_factory/api.py` | HTTP API and static dashboard |
| `asset_factory/worker.py`, `store.py`, `locking.py` | Queue, persistence, single-worker guarantee |
| `asset_factory/backends.py` | Demo and SDXL generation backends |
| `asset_factory/imaging.py` | Background separation, QA, resizing, colour variants |
| `asset_factory/long_prompts.py` | Chunked long-prompt encoding |
| `asset_factory/references.py`, `reference_models.py` | Reference library and IP-Adapter model handling |
| `asset_factory/model_registry.py` | Model download, licence capture, SHA-256 verification |
| `asset_factory/training/` | Dataset, cache, trainer, evaluation and training UI |
| `asset_factory/static/` | Dashboard and training pages |
| `tests/` | pytest suite (API, queue, art direction, training) |

## Tech stack

Python 3.11, FastAPI, Uvicorn, Pydantic, SQLite, Pillow, NumPy, SciPy, PyTorch, diffusers, transformers, accelerate, peft, safetensors, pytest.

## Quick start (Windows / PowerShell)

Python 3.11 (64-bit) is required.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-core.txt
```

### Demo mode (no GPU, no model download)

```powershell
.\.venv\Scripts\python.exe -m asset_factory serve --backend demo --data-dir data_demo
```

Open http://127.0.0.1:7860. The demo backend only draws a geometric test image, so it checks the queue, PNG output and API. Demo assets cannot be approved for production or exported, and the system never falls back to demo mode when SDXL fails.

### Real SDXL generation

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-ai.txt
.\.venv\Scripts\python.exe -m asset_factory doctor
.\.venv\Scripts\python.exe -m asset_factory prepare-model --accept-model-license
.\.venv\Scripts\python.exe -m asset_factory serve --backend sdxl --offload model
```

Model weights are **not** part of this repository. `prepare-model` downloads SDXL once, stores its licence and records SHA-256 hashes; after that, generation runs from local files. `--accept-model-license` is your explicit acceptance of the model licence. See [SOURCES.md](SOURCES.md).

GPU behaviour (VRAM fit, throughput, output quality) is not covered by the automated tests. Run `doctor` first and send a single job on the first run.

## Command line

| Command | What it does |
| --- | --- |
| `serve` | Start the local UI and the durable queue worker |
| `doctor` | Show Python, dependencies and real CUDA availability |
| `prepare-model` / `verify-model` | Download SDXL once / verify it offline by hash |
| `prepare-reference-model` / `verify-reference-model` | Optional IP-Adapter and image encoder, same pattern |
| `submit` | Send a local JSON asset brief to the running API (see `examples/`) |
| `register-lora` | Register an existing SDXL LoRA with source and licence metadata |

## HTTP API

| Method and path | Purpose |
| --- | --- |
| `GET /api/health`, `GET /api/session`, `GET /api/config` | Status and configuration |
| `POST /api/prompts/preview` | Count tokens and chunks without loading the model |
| `POST /api/jobs`, `GET /api/jobs`, `GET /api/jobs/{id}` | Create and inspect jobs |
| `POST /api/jobs/{id}/cancel`, `POST /api/jobs/{id}/review` | Cancel, approve or reject |
| `GET /api/jobs/{id}/image/{variant}`, `.../manifest`, `.../export` | Result image, provenance manifest, ZIP export |
| `POST /api/plans/color-sorting` | Expand a simple asset plan into several jobs |
| `POST /api/references`, `GET /api/references` | Reference library |
| `POST /api/profiles/{game_id}`, `GET /api/profiles/{game_id}` | Per-game art profile |

Write requests need a per-session token (`X-Factory-Token`), cross-origin writes are rejected, and the server only answers on `127.0.0.1` and `localhost`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

The suite runs on CPU and does not need model weights. The V1.3 report ([TEST_REPORT_V1_3.md](TEST_REPORT_V1_3.md)) records 131 passing tests. [TEST_REPORT.md](TEST_REPORT.md) and the other versioned reports state what was not covered, such as real GPU runs, VRAM fit and training convergence.

## Documentation

The detailed guides are written in Turkish, and their screenshots and UI labels refer to the earlier Turkish interface:

- [GUIDE_TR.md](GUIDE_TR.md): original installation and usage guide
- [UPDATE_V1_1.md](UPDATE_V1_1.md): style references, long prompts, output kinds
- [UPDATE_V1_2.md](UPDATE_V1_2.md): mobile casual props, combined style and canvas
- [TRAINING_V1_3.md](TRAINING_V1_3.md): local style LoRA training
- [SOURCES.md](SOURCES.md), [TRAINING_SOURCES.md](TRAINING_SOURCES.md): models, licences and sources

## What is not included

Model weights, generated assets, the SQLite database, reference images, training images and any trained LoRA are kept out of version control. Use only images you have the right to use as references or training data.
