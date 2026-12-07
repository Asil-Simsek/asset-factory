# Historical V1 report

For this update use [TEST_REPORT_V1_1.md](TEST_REPORT_V1_1.md). The report below describes the original V1 delivery.

# Validation report

Date: 2026-09-08

## Executed

```text
....................................                                     [100%]
36 passed in 7.11s
```

Command: `python -m pytest -q --disable-warnings --maxfail=1`

- Input validation and prompt policy guards.
- SQLite persistence, atomic claims across threads, queue limits and rollback.
- OS worker lock, bounded retries, interrupted-job recovery and cancellation.
- Flat-background removal, enclosed-detail preservation, crop/empty-mask rejection.
- Alpha-preserving resize and recolor; bounded same-game duplicate heuristic.
- Demo mode production-approval block.
- Human review and export; tampered file rejection.
- Model and LoRA manifest/hash verification, using tiny test fixtures.
- API token/origin/host guards, routing, planning, schema checks and missing-model errors.
- SDXL Python call contract using a MOCK pipeline and MOCK torch module.
- Real localhost Uvicorn HTTP smoke test using DEMO backend: enqueue, worker output,
  RGBA image retrieval, approval/export block, rejection, server restart and persistence.
- `python -m compileall -q asset_factory tests`: passed.
- `node --check asset_factory/static/app.js`: passed.

## Environment actually used

Python: 3.13.5
Platform: Linux-6.18.35-x86_64-with-glibc2.41
CUDA availability: false. Installed torch is CPU-only.

```json
{
  "fastapi": "0.128.2",
  "uvicorn": "0.48.0",
  "pydantic": "2.13.4",
  "Pillow": "12.3.0",
  "numpy": "2.3.5",
  "scipy": "1.17.0",
  "pytest": "9.0.2",
  "httpx": "0.28.1",
  "torch": "2.10.0+cpu"
}
```

## NOT validated

- Real SDXL weight download, full Hugging Face runtime installation or GPU inference.
- RTX 3060 VRAM consumption, throughput, output quality or style consistency.
- Actual LoRA weight compatibility or training quality. LoRA training is not implemented.
- Windows/CUDA or Python 3.11 installation (the test runtime was Linux/Python 3.13).
- End-to-end browser interaction and visual layout: Chromium navigation to the local
  test server was blocked by this environment's administrator policy. HTTP routes,
  static-file serving and JavaScript syntax were tested separately.
- Comprehensive IP clearance, OCR, learned segmentation, store compliance or production certification.

The eligible geometric backend used in review/export tests exists only in the test
suite. It is NOT a substitute for real SDXL inference and is not reachable through
the production CLI/API. Explicit DEMO output cannot be approved or exported.

The dependency files pin direct versions, not an all-platform transitive hash lock.
Capture `pip freeze` after installation and repeat the tests in the target environment.
