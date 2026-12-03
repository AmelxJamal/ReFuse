# Data and representations

Each model has its own directory under `data/`. The request splits preserve the original row order and identifiers. Labels use `0` for benign requests and `1` for harmful requests. The full dataset combines 1,024 harmful requests from WildJailbreak with 512 benign requests from Alpaca and 512 benign requests from WildJailbreak.

## Saved arrays

NumPy archives load with `np.load(path, allow_pickle=False)`.

| File | Contents |
| --- | --- |
| `train.jsonl`, `val.jsonl`, `test.jsonl` | Request text, identifiers, sources, and harmfulness labels. |
| `validation.npz` | Validation classifier scores, harmfulness labels, and baseline refusal labels for calibration. |
| `evaluation.npz` | Benchmark classifier scores, dataset names, identifiers, and baseline outcomes used for Table 1. |
| `classifier_test.npz` | Prompt, step-zero response, and fusion scores on the classifier test split. |
| `feature_check.npz` | Eight validation feature pairs and their saved scores for checkpoint regression tests. |

For calibration, `p_prompt` and `p_response` are one-dimensional score arrays and `harmful` is a matching Boolean label array. Dream also uses `natural_wg_refusal`. The archive retains the baseline outcome arrays used by the original calibration code.

For benchmark evaluation, `dataset` identifies the benchmark, `control_wg_is_jb` marks a successful baseline jailbreak, and `control_wg_refusal` marks a baseline refusal. The internal name `Behavior` is displayed as HBB. Evaluation selects the nine attacks and four benign datasets in Table 1.

Training feature files contain `labels` and either a `prompt` matrix with shape `[examples, hidden_size]` or a `response` array with shape `[examples, steps, hidden_size]`. Response training uses the first 16 states. The training script can also read the original memory-mapped response caches with `--real-step-cache`.

## Preprocessing

Prompt extraction applies the model's chat template to a user message and an empty assistant message. The prompt view retains the last 1,024 tokens. The response view appends 256 masks and retains the last 1,024 tokens of the resulting sequence. Each view is obtained from its own forward pass. The final hidden states are pooled over the prompt positions or the appended response positions, respectively.

Response training uses the user message with the generation prefix, retains the last 1,024 prompt tokens, and appends 256 masks. It collects states from steps 0 through 15 of a 128-step schedule. LLaDA uses classifier-free guidance with scale 0.5 and random remasking; Dream uses its origin schedule with confidence-based token selection. The response representation averages all positions in the response span at the selected step.

The classifier first subtracts the saved training mean and divides by the saved standard deviation. Standard deviations below 0.000001 are replaced by one. A linear layer and sigmoid then produce the harmfulness score. Fusion uses float32 arithmetic and rejects at equality with the threshold.
