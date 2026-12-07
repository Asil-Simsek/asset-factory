# V1.2 implementation sources

Exact versioned API references and limitations: [UPDATE_V1_2.md](UPDATE_V1_2.md).

# V1.1 sources

Additional versioned sources and license/model-card caveats are in [UPDATE_V1_1.md](UPDATE_V1_1.md).

# Primary implementation references

Checked 2026-09-08. Direct dependency releases are pinned; this is not a claim
that they are the newest releases. Model weights are not bundled.

## SDXL model and license

```text
https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0
https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md
https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/main/text_encoder
https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/main/tokenizer_2
```

The preparation command resolves and records the actual immutable revision and
retains the license text from that revision. Model acceptance does not provide
third-party intellectual-property clearance for generated assets.

## Runtime APIs

```text
https://huggingface.co/docs/diffusers/main/en/using-diffusers/sdxl
https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading_adapters
https://huggingface.co/docs/huggingface_hub/en/guides/download
https://pytorch.org/get-started/previous-versions/
```

The code deliberately targets Diffusers 0.36.0's `torch_dtype` interface instead
of silently following future changes in the main documentation. PyTorch's
2.10.0 + torchvision 0.25.0 CUDA 12.6 command is taken from the versioned install guide.

## Pinned AI package releases

```text
https://pypi.org/project/diffusers/0.36.0/
https://pypi.org/project/transformers/4.57.3/
https://pypi.org/project/peft/0.18.0/
https://pypi.org/project/accelerate/1.12.0/
```

Before selling or redistributing a binary, separately inventory the exact
resolved dependencies, notices, weights and adapters. This source package is
not a completed legal audit or a license grant for third-party assets.
No project-wide open-source license has been chosen on your behalf.
