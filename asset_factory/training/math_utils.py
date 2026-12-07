"""Small training primitives, separately testable without Diffusers or a GPU."""
from __future__ import annotations


def min_snr_loss(prediction, target, timesteps, alphas_cumprod, gamma: float, prediction_type: str):
    import torch
    loss = (prediction.float() - target.float()).square().mean(dim=tuple(range(1, prediction.ndim)))
    alpha = alphas_cumprod.to(prediction.device, dtype=torch.float32)[timesteps]
    snr = alpha / (1.0 - alpha).clamp_min(1e-8)
    weights = torch.minimum(snr, torch.full_like(snr, gamma))
    if prediction_type == "epsilon":
        weights = weights / snr.clamp_min(1e-8)
    elif prediction_type == "v_prediction":
        weights = weights / (snr + 1.0)
    else:
        raise ValueError(f"Unsupported prediction type: {prediction_type}")
    return (loss * weights).mean()


def time_ids(resolution: int, device, dtype):
    import torch
    # All training images are canonical, aspect-padded squares; no hidden crop.
    return torch.tensor([[resolution, resolution, 0, 0, resolution, resolution]], device=device, dtype=dtype)


def checkpoint_name(step: int) -> str:
    if step < 0:
        raise ValueError("Negative checkpoint step")
    return f"checkpoint-{step:06d}"


def save_training_state(path, state: dict) -> None:
    import os
    import torch
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_training_state(path) -> dict:
    import torch
    # Only tensors/primitives from this trainer, not arbitrary pickled classes.
    return torch.load(path, map_location="cpu", weights_only=True)
