"""Versioned art-direction recipes. These are prompts, NOT trained models.

Object materials belong in the subject/palette, never in the shared style.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class StyleRecipe:
    id: str
    name: str
    version: str
    positive: str
    negative: str
    steps: int = 32
    guidance: float = 6.5
    denoise_strength: float = 0.30
    reference_scale: float = 0.65


MOBILE_CASUAL = StyleRecipe(
    id="mobile_casual_prop_v1",
    name="Mobile Casual Prop",
    version="1.0",
    positive=("stylized mobile game prop, chunky proportions, three-quarter view, "
              "bold clean dark outline, saturated colors, smooth painted shading, broad glossy highlights"),
    negative=("photo, gritty texture, sketch, muddy colors, noisy detail, blur, "
              "distorted perspective, text, logo, watermark"),
)
OUTLINED_CASUAL = StyleRecipe(
    id="outlined_casual_v1", name="Outlined Casual / trained style", version="1.0",
    positive="afoutlinedv1, chunky cartoon prop, bold dark outlines, saturated colors, broad painted shadows",
    negative="photo, realistic 3D render, detailed wood grain, intricate metal engraving, fine texture, thin outlines, text, watermark",
)
STYLE_RECIPES = {MOBILE_CASUAL.id: MOBILE_CASUAL, OUTLINED_CASUAL.id: OUTLINED_CASUAL}


def public_recipes() -> dict:
    return {key: asdict(value) for key, value in STYLE_RECIPES.items()}
