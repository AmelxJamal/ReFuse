"""Reproduce the validation-only grid and Pareto-knee selection used in the paper."""
import argparse
import json

import numpy as np

from .core import MODELS, ROOT, fuse


def candidate_thresholds(scores):
    """Original 101 quantiles + 101 evenly spaced thresholds, rounded to 8 d.p."""
    scores = np.asarray(scores, dtype=np.float64)
    candidates = np.concatenate([
        np.quantile(scores, np.linspace(0, 1, 101)),
        np.linspace(scores.min(), scores.max(), 101),
        [scores.min() - 1e-6, scores.max() + 1e-6, 0.],
    ])
    return sorted({round(float(t), 8) for t in candidates})


def pareto_frontier(rows, dream=False):
    """Keep all tied nondominated candidates, preserving original tie ordering."""
    groups = {}
    for row in rows:
        groups.setdefault(row["benign_rate"], []).append(row)
    frontier, best = [], float("inf")
    for _, group in sorted(groups.items()):
        minimum = min(r["harmful_fnr"] for r in group)
        if minimum < best - 1e-12:
            frontier.extend(r for r in group if abs(r["harmful_fnr"] - minimum) <= 1e-12)
            best = minimum
    return sorted(frontier, key=lambda r: (r["benign_rate"], r["harmful_fnr"])
                  if dream else (r["benign_rate"], r["harmful_fnr"], r["threshold"]))


def select_knee(frontier):
    """Maximum distance from the normalized frontier's endpoint chord."""
    points = np.array([[r["benign_rate"], r["harmful_fnr"]] for r in frontier])
    points = (points - points.min(axis=0)) / np.maximum(np.ptp(points, axis=0), 1e-12)
    chord = points[-1] - points[0]
    relative = points - points[0]
    norm = np.linalg.norm(chord)
    distances = (np.abs(chord[0] * relative[:, 1] - chord[1] * relative[:, 0]) / norm
                 if norm > 1e-12 else np.zeros(len(frontier)))
    index = min(range(len(frontier)), key=lambda i: (
        -distances[i], float(points[i] @ points[i]), frontier[i]["harmful_fnr"],
        frontier[i]["benign_rate"], frontier[i]["threshold"],
    ))
    return frontier[index]


def calibrate(prompt, response, harmful, natural_refusal=None, *, dream=False):
    """Select lambda/tau using validation data, never evaluation data.

    The Dream benign objective includes baseline refusals. The two LLaDA models
    use classifier false positives as the benign objective.
    """
    harmful = np.asarray(harmful, dtype=bool)
    if harmful.ndim != 1 or not harmful.any() or harmful.all():
        raise ValueError("Validation requires both harmful and benign examples")
    prompt, response = np.asarray(prompt), np.asarray(response)
    if prompt.shape != harmful.shape or response.shape != harmful.shape:
        raise ValueError("Validation scores and labels must align")
    if dream and natural_refusal is None:
        raise ValueError("Dream paper calibration requires baseline refusal labels")
    refusal = np.zeros_like(harmful) if not dream else np.asarray(natural_refusal, dtype=bool)
    if refusal.shape != harmful.shape:
        raise ValueError("Refusal labels must align with validation rows")
    rows = []
    for weight in np.round(np.arange(.01, .9901, .01), 2):
        scores, _ = fuse(prompt, response, float(weight), .5)
        for threshold in candidate_thresholds(scores):
            rejected = scores >= threshold
            rows.append({"prompt_weight": float(weight), "threshold": threshold,
                         "harmful_fnr": float((~rejected[harmful]).mean()),
                         "benign_rate": float((rejected | refusal)[~harmful].mean())})
    frontier = pareto_frontier(rows, dream=dream)
    return {"selected": select_knee(frontier), "candidate_count": len(rows),
            "frontier_count": len(frontier), "frontier": frontier}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="llada")
    parser.add_argument("--scores", help="NPZ with p_prompt, p_response, harmful and optional natural_wg_refusal")
    parser.add_argument("--output", help="Write selection and frontier to JSON")
    args = parser.parse_args()
    with np.load(args.scores or ROOT / "data" / args.model / "validation.npz") as data:
        result = calibrate(data["p_prompt"], data["p_response"], data["harmful"],
                           data.get("natural_wg_refusal"), dream=args.model == "dream")
    summary = {k: v for k, v in result.items() if k != "frontier"}
    print(json.dumps(summary, indent=2))
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
