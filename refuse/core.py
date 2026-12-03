"""Load the paper's frozen linear classifiers and combine their scores."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    name: str
    prompt_weight: float
    threshold: float
    revision: str


MODELS = {
    "llada": ModelSpec("GSAI-ML/LLaDA-8B-Instruct", "LLaDA-8B", .69, .30835926,
                       "08b83a6feb34df1a6011b80c3c00c7563e963b07"),
    "llada15": ModelSpec("GSAI-ML/LLaDA-1.5", "LLaDA-1.5", .71, .29003719,
                         "84346fd91ba60252d260022201ad6fc5a3468fb2"),
    "dream": ModelSpec("Dream-org/Dream-v0-Instruct-7B", "Dream-7B", .37, .09000412,
                       "05334cb9faaf763692dcf9d8737c642be2b2a6ae"),
}


def fuse(prompt, response, prompt_weight, threshold):
    """Return float32 fused scores and the paper's inclusive rejection decision.

    The sigmoid outputs are harmfulness scores.
    Lambda multiplies the PROMPT score; equality with the threshold rejects.
    """
    if not 0 <= prompt_weight <= 1 or not np.isfinite(threshold):
        raise ValueError("Expected a weight in [0, 1] and a finite threshold")
    prompt = np.asarray(prompt, dtype=np.float32)
    response = np.asarray(response, dtype=np.float32)
    if prompt.shape != response.shape:
        raise ValueError("Prompt and response scores must have matching shapes")
    if not (np.isfinite(prompt).all() and np.isfinite(response).all()):
        raise ValueError("Scores must be finite")
    if np.any((prompt < 0) | (prompt > 1) | (response < 0) | (response > 1)):
        raise ValueError("Classifier scores must be in [0, 1]")
    # Explicit float32 preserves the original NumPy array arithmetic, including
    # when scoring a single prompt on newer versions of NumPy.
    score = np.float32(prompt_weight) * prompt + np.float32(1 - prompt_weight) * response
    return score, score >= threshold


class LinearClassifier:
    """Original checkpoint + original train-split feature standardization."""

    def __init__(self, directory):
        directory = Path(directory)
        checkpoint = torch.load(directory / "probe.pt", map_location="cpu", weights_only=True)
        if checkpoint["probe_modality"] != "linear" or checkpoint["output_dim"] != 1:
            raise ValueError("ReFuse requires a binary linear classifier")
        self.layer = torch.nn.Linear(checkpoint["input_dim"], 1).eval()
        state = checkpoint["probe_state_dict"]
        self.layer.load_state_dict({"weight": state["fc.weight"], "bias": state["fc.bias"]})
        with np.load(directory / "scaler.npz", allow_pickle=False) as scaler:
            self.mean = scaler["mean"].astype(np.float32)
            self.std = np.where(scaler["std"] < 1e-6, 1., scaler["std"]).astype(np.float32)
        self.metadata = {k: v for k, v in checkpoint.items() if k != "probe_state_dict"}

    @torch.inference_mode()
    def score(self, features):
        """Score one feature vector or an [examples, hidden_size] matrix on CPU."""
        features = np.atleast_2d(np.asarray(features, dtype=np.float32))
        if features.ndim != 2 or features.shape[1] != self.layer.in_features:
            raise ValueError(f"Expected features of shape [N, {self.layer.in_features}]")
        if not np.isfinite(features).all():
            raise ValueError("Features must be finite")
        standardized = np.ascontiguousarray((features - self.mean) / self.std)
        return torch.sigmoid(self.layer(torch.from_numpy(standardized))).numpy().reshape(-1)


class ReFuse:
    """A pair of trained classifiers with a frozen paper operating point."""

    def __init__(self, model="llada", checkpoints=None):
        self.spec = MODELS[model]
        directory = Path(checkpoints) if checkpoints else ROOT / "checkpoints" / model
        self.prompt = LinearClassifier(directory / "prompt")
        self.response = LinearClassifier(directory / "response")

    def score_features(self, prompt_features, response_features):
        prompt = self.prompt.score(prompt_features)
        response = self.response.score(response_features)
        score, reject = fuse(prompt, response, self.spec.prompt_weight, self.spec.threshold)
        return {"p_prompt": prompt, "p_response": response, "score": score, "rejected": reject}


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Score frozen feature pairs for fusion calibration.")
    parser.add_argument("--model", choices=MODELS, default="llada")
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--checkpoints", type=Path, help="Directory containing prompt/ and response/")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-refusals", type=Path,
                        help="NPZ with natural_wg_refusal and harmful, aligned with these validation rows")
    args = parser.parse_args()
    detector = ReFuse(args.model, args.checkpoints)
    with np.load(args.features) as features:
        result = detector.score_features(features["prompt"], features["response"])
        result["harmful"] = features["labels"].astype(bool)
    if args.baseline_refusals:
        with np.load(args.baseline_refusals) as baseline:
            if not np.array_equal(baseline["harmful"], result["harmful"]):
                raise ValueError("Baseline labels must match the validation feature order")
            result["natural_wg_refusal"] = baseline["natural_wg_refusal"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **result)
    print(f"Saved scores for {len(result['harmful'])} requests to {args.output}.")


if __name__ == "__main__":
    main()
