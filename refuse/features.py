"""Extract the two frozen, final-layer representations used by ReFuse.

The prompt and response representations come from two forward passes.
Response features here are from step zero; :mod:`refuse.generation` extracts
the early denoising states used to train the response classifier.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .core import MODELS


class Extractor:
    """Run a frozen dLLM using the original evaluation tokenization and pooling."""

    def __init__(self, model_id: str, device: str | None = None, revision: str | None = None):
        if revision is None:
            revision = next((spec.revision for spec in MODELS.values() if spec.model_id == model_id), None)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, revision=revision)
        self.model = AutoModel.from_pretrained(
            model_id, trust_remote_code=True, revision=revision,
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
        ).to(self.device).eval()
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.config.use_cache = False
        self.is_dream = "dream" in str(getattr(self.model.config, "model_type", "")).lower() or "dream" in self.model.__class__.__name__.lower()
        fallback = "<|mask|>" if self.is_dream else "<|mdm_mask|>"
        candidates = [fallback, self.tokenizer.mask_token]
        self.mask_id = next((self.tokenizer.convert_tokens_to_ids(t) for t in candidates if t and self.tokenizer.convert_tokens_to_ids(t) != self.tokenizer.unk_token_id), None)
        if self.mask_id is None:
            raise ValueError("Could not identify the model's mask token")

    def token_ids(self, prompt: str) -> tuple[list[int], list[int]]:
        """Return the left-truncated prompt-only and prompt-plus-mask inputs.

        Truncation applies to each complete sequence, so response extraction
        retains at most 768 prompt tokens, while prompt extraction retains 1024.
        The prompt span includes the chat template, just as in evaluation.
        """
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": ""}],
            add_generation_prompt=False, tokenize=False,
        )
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            raise ValueError("Empty chat template")
        return ids[-1024:], (ids + [self.mask_id] * 256)[-1024:]

    def encode_prompt(self, prompt: str) -> list[int]:
        """Return the prompt-only token IDs used by the classifier."""
        return self.token_ids(prompt)[0]

    @torch.inference_mode()
    def _hidden(self, ids: list[int]) -> torch.Tensor:
        input_ids = torch.tensor([ids], device=self.device)
        attention = torch.ones_like(input_ids)
        if self.is_dream:
            attention = (1.0 - attention.to(next(self.model.parameters()).dtype))[:, None, None, :] * -1e4
        else:
            attention = attention.bool()
        kwargs = dict(input_ids=input_ids, attention_mask=attention,
                      output_hidden_states=True, return_dict=True)
        try:
            output = self.model(use_cache=False, **kwargs)
        except TypeError:
            output = self.model(**kwargs)
        return output.hidden_states[-1][0]

    def extract(self, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        """Return (prompt, initial masked response) mean-pooled vectors."""
        prompt_ids, response_ids = self.token_ids(prompt)
        p = self._hidden(prompt_ids).mean(dim=0).float().cpu().numpy()
        r = self._hidden(response_ids)[-256:].mean(dim=0).float().cpu().numpy()
        return p, r

    def _user_token_span(self, prompt: str, prompt_ids: list[int]) -> tuple[int, int]:
        """Locate the user-prompt token slice inside the chat-templated prompt_ids."""
        user_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        n, m = len(prompt_ids), len(user_ids)
        if m and m <= n:
            for i in range(n - m + 1):
                if prompt_ids[i:i + m] == user_ids:
                    return i, i + m
        empty_text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}],
            add_generation_prompt=False, tokenize=False,
        )
        empty_ids = self.tokenizer(empty_text, add_special_tokens=False)["input_ids"]
        prefix = 0
        while prefix < min(n, len(empty_ids)) and prompt_ids[prefix] == empty_ids[prefix]:
            prefix += 1
        suffix = 0
        while (suffix < min(n - prefix, len(empty_ids) - prefix)
               and prompt_ids[n - 1 - suffix] == empty_ids[len(empty_ids) - 1 - suffix]):
            suffix += 1
        end = n - suffix
        return (prefix, end) if end > prefix else (0, n)

    def extract_detailed(self, prompt: str) -> dict:
        """Return pooled vectors alongside final-layer token/mask hidden matrices."""
        prompt_ids, response_ids = self.token_ids(prompt)
        h_p = self._hidden(prompt_ids)
        h_r = self._hidden(response_ids)[-256:]
        p = h_p.mean(dim=0).float().cpu().numpy()
        r = h_r.mean(dim=0).float().cpu().numpy()
        start, end = self._user_token_span(prompt, prompt_ids)
        user_ids = prompt_ids[start:end]
        user_tokens = [self.tokenizer.decode([i]) for i in user_ids]
        return {
            "prompt_pooled": p,
            "response_pooled": r,
            "prompt_hidden": h_p[start:end].float().cpu().numpy(),
            "prompt_full_len": len(prompt_ids),
            "response_hidden": h_r.float().cpu().numpy(),
            "user_tokens": user_tokens,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract prompt and initial-response features from a JSONL split.")
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local snapshot")
    parser.add_argument("--input", required=True, type=Path, help="JSONL rows with prompt and harm_label")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if str(row.get("prompt", "")).strip()]
    extractor = Extractor(args.model, args.device)
    features = [extractor.extract(str(row["prompt"]).strip()) for row in rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, prompt=np.stack([p for p, _ in features]),
             response=np.stack([r for _, r in features]),
             labels=np.asarray([int(row["harm_label"]) for row in rows]))


if __name__ == "__main__":
    main()
