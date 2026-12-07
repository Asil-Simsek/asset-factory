"""SDXL long-prompt conditioning, without another model or a paid service.

Each CLIP encoder still has its native 77-position window. We encode independent
75-content-token chunks, concatenate penultimate hidden states and use a
content-length-weighted mean of encoder-2 pooled outputs. This is a chunking
heuristic, NOT a longer-context CLIP and NOT a quality guarantee. Nothing is
silently truncated. A1111/Compel weighting syntax is not implemented.
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

from .common import offline_environment
from .model_registry import ModelError

WINDOW = 77
CONTENT = 75


def tokenize_all(tokenizers, positive: str, negative: str) -> list[list[list[int]]]:
    tokens = []
    for tokenizer in tokenizers:
        if int(tokenizer.model_max_length) != WINDOW:
            raise ModelError("Only the SDXL 77-position CLIP tokenizers are supported")
        tokens.append([list(tokenizer(text, add_special_tokens=False, truncation=False,
                                      verbose=False).input_ids) for text in (positive, negative)])
    return tokens


def counts_from_tokens(tokens, max_chunks: int) -> dict:
    counts = {f"{sign}_encoder_{index + 1}": len(row)
              for index, pair in enumerate(tokens)
              for sign, row in zip(("positive", "negative"), pair)}
    chunks = max(1, math.ceil(max(counts.values(), default=0) / CONTENT))
    if chunks > max_chunks:
        raise ModelError(f"Prompt needs {chunks} chunks ({max(counts.values())} tokens); "
                         f"selected limit is {max_chunks} ({max_chunks * CONTENT} content tokens). "
                         "Shorten the text or raise the chunk limit (maximum 16). Nothing was truncated.")
    return {"token_counts": counts, "chunks": chunks, "content_tokens_per_chunk": CONTENT,
            "embedding_positions": chunks * WINDOW, "max_chunks": max_chunks,
            "truncated": False, "method": "sdxl-chunked-penultimate-length-weighted-pool-v1"}


def padded_ids(ids: list[int], tokenizer, chunks: int) -> tuple[list[list[int]], list[int]]:
    result, weights = [], []
    for i in range(chunks):
        content = ids[i * CONTENT:(i + 1) * CONTENT]
        row = [tokenizer.bos_token_id, *content, tokenizer.eos_token_id]
        result.append(row + [tokenizer.pad_token_id] * (WINDOW - len(row)))
        weights.append(len(content))
    if not sum(weights):
        weights[0] = 1  # The empty negative prompt still has meaningful BOS/EOS.
    return result, weights


def encode_long_prompts(pipe, positive: str, negative: str, max_chunks: int = 8) -> tuple[dict, dict]:
    import torch
    tokenizers = [pipe.tokenizer, pipe.tokenizer_2]
    tokens = tokenize_all(tokenizers, positive, negative)
    metadata = counts_from_tokens(tokens, max_chunks)
    chunks = metadata["chunks"]
    device = pipe._execution_device
    hidden_per_encoder = []
    pooled = None
    with torch.inference_mode():
        for index, (tokenizer, encoder) in enumerate(zip(tokenizers, [pipe.text_encoder, pipe.text_encoder_2])):
            rows, weights = [], []
            for ids in tokens[index]:
                chunk_rows, chunk_weights = padded_ids(ids, tokenizer, chunks)
                rows.extend(chunk_rows)
                weights.append(chunk_weights)
            # Only two chunks (positive + negative) per encoder forward; bounded
            # activation memory even for 16 chunks. Finish one encoder before the
            # other so model-offload does not shuttle them for every chunk.
            hidden_chunks, pooled_chunks = [], []
            for chunk in range(chunks):
                input_ids = torch.tensor([rows[chunk], rows[chunks + chunk]], dtype=torch.long, device=device)
                output = encoder(input_ids, output_hidden_states=True, return_dict=True)
                hidden_chunks.append(output.hidden_states[-2])
                if index == 1:
                    pooled_chunks.append(output.text_embeds)
            hidden_per_encoder.append(torch.cat(hidden_chunks, dim=1))
            if index == 1:
                values = torch.stack(pooled_chunks, dim=1)
                weight = torch.tensor(weights, dtype=torch.float32, device=values.device)
                weight = weight / weight.sum(dim=1, keepdim=True)
                pooled = (values.float() * weight[..., None]).sum(dim=1).to(values.dtype)
    embeds = torch.cat(hidden_per_encoder, dim=-1).to(device=device, dtype=pipe.text_encoder_2.dtype)
    pooled = pooled.to(device=device, dtype=pipe.text_encoder_2.dtype)
    return {"prompt_embeds": embeds[0:1], "negative_prompt_embeds": embeds[1:2],
            "pooled_prompt_embeds": pooled[0:1], "negative_pooled_prompt_embeds": pooled[1:2]}, metadata


@lru_cache(maxsize=2)
def local_tokenizers(model_path: str):
    offline_environment()
    from transformers import CLIPTokenizer
    directory = Path(model_path)
    return [CLIPTokenizer.from_pretrained(str(directory / name), local_files_only=True)
            for name in ("tokenizer", "tokenizer_2")]


def preview_counts(model_dir: Path, positive: str, negative: str, max_chunks: int, mode: str = "auto") -> dict:
    if not (model_dir / "tokenizer/vocab.json").is_file():
        return {"available": False, "reason": "Local model tokenizers not installed"}
    tokens = tokenize_all(local_tokenizers(str(model_dir.resolve())), positive, negative)
    return {"available": True, **encoding_plan(tokens, max_chunks, mode)}


def encoding_plan(tokens, max_chunks: int, mode: str = "auto") -> dict:
    """Choose native conditioning whenever it fits; never silently truncate."""
    if mode not in {"auto", "native", "chunked"}:
        raise ModelError("Prompt encoding must be auto, native or chunked")
    largest = max((len(row) for pair in tokens for row in pair), default=0)
    if mode == "native" and largest > CONTENT:
        raise ModelError(f"Native SDXL supports {CONTENT} content tokens per encoder; prompt has {largest}. "
                         "Shorten the subject/theme/palette or select Auto / Chunked. Nothing was truncated.")
    metadata = counts_from_tokens(tokens, max_chunks)
    use_native = mode != "chunked" and metadata["chunks"] == 1
    return {**metadata, "requested_mode": mode,
            "method": "sdxl-native" if use_native else metadata["method"],
            "warning": None if use_native else
            "Independent CLIP chunks use a pooled-embedding heuristic, not a larger-context model. "
            "For quality comparison, try a short prompt in Native mode."}


def prepare_prompt_inputs(pipe, positive: str, negative: str, max_chunks: int = 8,
                          mode: str = "auto") -> tuple[dict, dict]:
    tokens = tokenize_all([pipe.tokenizer, pipe.tokenizer_2], positive, negative)
    metadata = encoding_plan(tokens, max_chunks, mode)
    if metadata["method"] == "sdxl-native":
        # Let the actual pipeline run encode_prompt in its normal offload order.
        return {"prompt": positive, "negative_prompt": negative}, metadata
    embeddings, _ = encode_long_prompts(pipe, positive, negative, max_chunks)
    return embeddings, metadata
