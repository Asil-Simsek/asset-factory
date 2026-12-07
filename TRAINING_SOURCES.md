# Training implementation references - checked 2026-09-08

Primary references for the design; no external repository is cloned at runtime.
The trainer is an independent local implementation using the already installed APIs, not a bundled copy of the full Hugging Face training script.

- Hugging Face Diffusers v0.36.0 SDXL LoRA training example (Apache-2.0):
  https://raw.githubusercontent.com/huggingface/diffusers/v0.36.0/examples/text_to_image/train_text_to_image_lora_sdxl.py
  UNet attention LoRA targets, frozen base weights, fp32 trainable adapters, noise-prediction objective, save format.
- Official SDXL training guide, pinned documentation version:
  https://huggingface.co/docs/diffusers/v0.36.0/training/sdxl
  Frozen embedding/latent caching and memory-management concepts. Full-model-training examples in that guide do not guarantee 12 GB LoRA fit.
- Official LoRA training documentation:
  https://huggingface.co/docs/diffusers/v0.36.0/en/training/lora
- SDXL Base 1.0 model license:
  https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md
  The locally downloaded immutable model revision and its exact license remain the authority for the user's installation.
- Supercell Fan Content Policy:
  https://supercell.com/en/fan-content-policy/
  Not treated as a blanket commercial training, derivative-model redistribution, or new-game asset license.

No claim is made that arbitrary internet artwork is public domain, that a style label clears source rights, or that model outputs are automatically original/rights-cleared.
No model weights, copyrighted game art, or training photographs are distributed with this update.
