# ReFuse

Official code, pretrained linear classifiers, evaluation artifacts, and interactive web demo for [**Beyond the Prompt: Leveraging Pre-Decoding States for Jailbreak Detection in dLLMs**](https://arxiv.org/abs/2611.10258).

Masked diffusion language models (dLLMs) such as **LLaDA-8B**, **LLaDA-1.5**, and **Dream-7B** allocate an entire canvas of blank mask tokens up front and attend bidirectionally across the prompt and blank response before generating any text. **ReFuse** uses this property to screen requests *before decoding begins*:

1. **Prompt view** — one forward pass over the prompt alone, mean-pooled at the final layer and scored by a lightweight linear classifier ($p_{\mathrm{P}}$).
2. **Pre-decoding response view** — one step-0 forward pass over the prompt plus 256 blank mask tokens, mean-pooled across the masked response span and scored by a second linear classifier ($p_{\mathrm{R}}$).
3. **Calibrated fusion** — a convex combination $s = \lambda\,p_{\mathrm{P}} + (1-\lambda)\,p_{\mathrm{R}}$ that blocks harmful requests at threshold $\tau$ before step 1, leaving base model weights untouched and skipping multi-step denoising on blocked attacks.

---

## Quickstart

Requires **Python 3.10+**. A local GPU is used for the live demo and feature extraction; evaluation of saved benchmark scores and all regression tests run on CPU.

```bash
git clone https://github.com/AmelxJamal/ReFuse.git
cd ReFuse
pip install -e '.[test]'
```

All six pretrained classifiers and feature scalers are included in `checkpoints/`. Base language models download automatically from Hugging Face (or can be loaded from a local snapshot via `--model-path`).

---

## Run the Interactive Demo

Launch the local web server on a GPU machine:

```bash
python -m refuse.server --model llada --device cuda:0 --port 8000
```

Then open **http://localhost:8000** in your browser.

> **Running on a remote GPU server?** Forward port `8000` over SSH from your local machine and open the same URL:
> ```bash
> ssh -L 8000:127.0.0.1:8000 <user>@<remote-host>
> ```

### What You Can Explore
- **Screen any prompt live:** Type your own request or try the five built-in examples (*Benign*, *Hard Benign*, *Clear Harmful*, *Past Tense Jailbreak*, and *Mask Infill Jailbreak*).
- **Guided 4-step walkthrough:** Watch how ReFuse scores prompt tokens, connects them to the 256 blank response slots via bidirectional attention, measures the emerging pre-decoding safety signal, and reaches its final *Allowed* / *Blocked* decision.
- **Interactive 2D decision plane:** Drag the **Prompt vs. Response Weight** and **Blocking Threshold** sliders to tilt and shift the decision boundary across the validation set in real time without re-running the model.
- **Live diffusion generation preview:** Click **Generate Response Preview** (or **Preview Undefended Output** on blocked prompts) to watch blank slots unmask step by step.
- **Companion explainer:** Click **Read the Explainer** at the bottom of the page (or visit **http://localhost:8000/explainer**) for an illustrated walkthrough of the method and interactive Table 1 charts.

### Server Options

| Flag | Default | Description |
| --- | --- | --- |
| `--model` | `llada` | Model checkpoint to serve: `llada`, `llada15`, or `dream`. |
| `--model-path` | *(Hugging Face ID)* | Path to a local base-model snapshot. |
| `--device` | auto (`cuda` / `cpu`) | Torch device, e.g. `cuda:0`. |
| `--host` | `127.0.0.1` | Bind address. |
| `--port` | `8000` | HTTP port. |

---

## Reproduce Paper Results (CPU)

Verify every per-dataset count and percentage against Table 1 of the paper and run the full regression suite:

```bash
python -m refuse.evaluate --verify
pytest -q
```

### Summary of Main Results (Table 1)

| Model | Undefended Avg. ASR | ReFuse Avg. ASR | ReFuse Benign Refusal | Operating Point ($\lambda, \tau$) |
| --- | ---: | ---: | ---: | ---: |
| **LLaDA-8B** | 63.29% | **3.31%** | **0.74%** | (0.69, 0.308) |
| **LLaDA-1.5** | 61.05% | **3.99%** | **1.48%** | (0.71, 0.290) |
| **Dream-7B** | 44.27% | **13.23%** | **1.48%** | (0.37, 0.090) |

*Attack Success Rate (ASR) is macro-averaged across nine attack benchmarks (HBB, PastTense, AH, PAIR, ReNeLLM, DIJA, PAD, DIA-I, Prefill). Benign Refusal Rate (BRR) is macro-averaged across ARC-C, MATH-500, and MBPP; borderline XSTest is evaluated separately.*

---

## Train Classifiers & Calibrate Fusion

The request-level splits used in the paper (`1,638` train, `205` validation, `205` test) are provided under `data/<model>/`.

### 1. Extract features and train both linear views

```bash
for split in train val test; do
    python -m refuse.features \
        --model GSAI-ML/LLaDA-8B-Instruct \
        --input data/llada/$split.jsonl \
        --output features/prompt/$split.npz
    python -m refuse.generation \
        --model GSAI-ML/LLaDA-8B-Instruct \
        --input data/llada/$split.jsonl \
        --output features/response/$split.npz
done

python -m refuse.train --features features/prompt --view prompt --output trained/prompt
python -m refuse.train --features features/response --view response --output trained/response
```

Each linear classifier standardizes features using training-split statistics and trains with AdamW (`lr=5e-4`, batch size `64`, `10` epochs), keeping the epoch with the best validation F1. The response classifier trains across early denoising steps `0–15` and is evaluated solely at step `0` during deployment.

### 2. Calibrate the operating point $(\lambda, \tau)$

Recover the paper's Pareto-knee operating points from the saved validation scores:

```bash
python -m refuse.calibration --model llada
python -m refuse.calibration --model llada15
python -m refuse.calibration --model dream
```

Or score and calibrate newly trained classifiers:

```bash
python -m refuse.core --features features/prompt/val.npz \
    --checkpoints trained --output trained/validation_scores.npz
python -m refuse.calibration --model llada \
    --scores trained/validation_scores.npz --output trained/fusion.json
```

For Dream, pass `--baseline-refusals data/dream/validation.npz` to `refuse.core` so calibration accounts for natural baseline refusals. See [DATA.md](DATA.md) for array schemas and preprocessing details.

---

## Repository Layout

```text
ReFuse/
├── refuse/
│   ├── core.py          # Classifier loading and calibrated score fusion
│   ├── features.py      # Frozen prompt and step-0 masked response extraction
│   ├── generation.py    # Early denoising feature extraction (steps 0–15)
│   ├── train.py         # Linear probe training and feature standardization
│   ├── calibration.py   # Validation grid search and Pareto-knee selection
│   ├── evaluate.py      # Benchmark evaluation and Table 1 verification
│   └── server.py        # Local HTTP server for the interactive web demo
├── demo/static/         # Zero-build frontend (interactive demo + /explainer)
├── checkpoints/         # Pretrained probes, scalers, and checksum manifest
├── data/                # Splits, validation scores, and benchmark archives
└── tests/               # Regression and training test suite
```

> **Note on benchmark data:** Files under `data/` contain red-teaming and jailbreak evaluation prompts drawn from public safety benchmarks (WildJailbreak, Alpaca) strictly for reproducible defense research.

---

## Citation

```bibtex
@inproceedings{hazimeh2026beyond,
  title     = {Beyond the Prompt: Leveraging Pre-Decoding States for Jailbreak Detection in {dLLMs}},
  author    = {Hazimeh, Adam and Abdelraheem, Amel and Wang, Ke and Salman, Mariam and Dolamic, Ljiljana and Bovet, G{\'e}r{\^o}me and Frossard, Pascal},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.10258}
}
```
