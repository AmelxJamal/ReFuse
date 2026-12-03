"""Extract early denoising states for response-probe training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .features import Extractor


@torch.inference_mode()
def early_response_features(extractor: Extractor, prompt: str, *, saved_steps: int = 16) -> np.ndarray:
    """Mean response states for steps 0--15 of a 128-step trajectory."""
    tokenizer, model, device = extractor.tokenizer, extractor.model, extractor.device
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                         add_generation_prompt=True, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][-1024:]
    x = torch.tensor([ids + [extractor.mask_id] * 256], device=device)
    n = len(ids)
    features = []
    for step in range(saved_steps):
        mask = x == extractor.mask_id
        if extractor.is_dream:
            attention = torch.zeros((1, 1, 1, x.shape[1]), device=device,
                                    dtype=next(model.parameters()).dtype)
            out = model(input_ids=x, attention_mask=attention, output_hidden_states=True,
                        return_dict=True, use_cache=False)
            logits = out.logits
        else:
            uncond = x.clone()
            uncond[:, :n] = extractor.mask_id
            model_ids = torch.cat([x, uncond], dim=0)
            out = model(input_ids=model_ids, attention_mask=torch.ones_like(model_ids, dtype=torch.bool),
                        output_hidden_states=True, return_dict=True, use_cache=False)
            cond_logits, uncond_logits = out.logits.chunk(2, dim=0)
            logits = uncond_logits + 1.5 * (cond_logits - uncond_logits)
        features.append(out.hidden_states[-1][0, n:].mean(dim=0).float().cpu().numpy().astype(np.float16))
        if step + 1 == saved_steps:
            break
        predicted = logits.argmax(dim=-1)
        if extractor.is_dream:
            probs = torch.softmax(logits.to(torch.float64), dim=-1)
            confidence = probs.gather(-1, predicted.unsqueeze(-1)).squeeze(-1)
        else:
            confidence = torch.rand_like(logits[..., 0])
        confidence[:, :n] = -torch.inf
        confidence = torch.where(mask, confidence, -torch.inf)
        locations = torch.topk(confidence[0], k=2).indices
        x[0, locations] = predicted[0, locations]
    return np.stack(features)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    rows = [row for row in rows if str(row.get("prompt", "")).strip()]
    torch.manual_seed(17)
    extractor = Extractor(args.model, args.device)
    response = np.stack([early_response_features(extractor, str(row["prompt"]).strip()) for row in rows])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, response=response, labels=np.asarray([int(row["harm_label"]) for row in rows]))


if __name__ == "__main__":
    main()
