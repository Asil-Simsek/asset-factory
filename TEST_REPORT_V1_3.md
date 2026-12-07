# Asset Factory V1.3 - validation report

Date: 2026-09-08. Product V1.3, package version 0.4.0.

## Executed

- 131 Python tests passed, including the 93 existing project tests and 38 new training/control tests.
- New tests cover dataset review requirements, explicit rights/style flags, source-change invalidation, aspect-preserving padding, exact pixel duplicate detection, grouped split leakage, manifest hash verification, invalid images, path escape rejection, hardware-vs-pilot dataset gates, same-data-directory GPU exclusion lock, checkpoint integrity, run selection, style policy application, API/CSRF behavior, and no untrained fallback.
- CPU PyTorch tests exercise the Min-SNR loss formulas, gradients through a TOY adapter with a frozen toy backbone, canonical time IDs, and optimizer/tensor-state serialization. This is NOT a real SDXL/PEFT training test.
- JavaScript syntax checks passed with Node for app.js and training.js. Python compilation passed.
- Chromium ran the training DOM via an offline FastAPI TestClient fetch bridge: empty workspace, image upload, per-image rights/style/caption review, dataset preparation. No JavaScript page errors. Test images were geometric SOFTWARE FIXTURES, not a licensed production training set or style evaluation.
- Browser requests to a live localhost server were blocked by this environment's browser policy; no claim of a complete live-browser Windows test is made. API integration and the existing HTTP smoke tests ran separately.

## Not executed / not established

- No CUDA GPU was available here. RTX 3060 12 GB VRAM fit, full-size SDXL backward, fp16 stability, LoRA convergence, training time, real SDXL checkpoint resume, and Diffusers/PEFT export/reload compatibility have NOT been executed in this environment.
- AI runtime packages were not available in this sandbox and pip installation could not access the network. API usage was checked against the official pinned v0.36.0 source/documentation; that is not a substitute for a real runtime integration test.
- No model weights were trained, included, or advertised as trained.
- No licensed production artwork dataset was supplied. Copyrighted screenshots in the conversation were not turned into a training set.
- No automated aesthetic/style/IP classifier is provided. Dataset and per-asset style decisions are operator judgments.
- 768 px / rank 16 / 1000 steps are proposed starting settings, not measured optimal values. The two-step smoke run on the user's GPU is required before the full pilot.
- Dataset minimums are workflow safeguards, not universal scientific sample-size requirements.

## User validation sequence

1. Apply the source update to V1.2 and retain its backup.
2. Import and review legitimately usable, stylistically consistent art in /training.
3. Stop generation. Run train-check --smoke, then train-style --smoke.
4. Run the full pilot with sufficient diverse reviewed images.
5. Run validate-style and inspect all paired images, including unseen subjects.
6. Only then use activate-style with real visual/rights approval.

See UPDATE_TEST_REPORT.md in the update package for updater-specific tests.
