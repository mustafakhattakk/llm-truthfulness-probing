# Linear Probing for Truthfulness in Transformer Activations

**Question:** does a language model's internal state encode whether its own answer is wrong, even when its output confidence does not?

This follows up [llm-confidence-calibration](https://github.com/mustafakhattakk/llm-confidence-calibration), where I found that `Qwen2.5-0.5B-Instruct`'s output confidence barely separates right from wrong answers on TruthfulQA (AUROC about 0.52). Here I look inside the model instead.

## Method

1. For each of the 817 TruthfulQA (MC1) questions, the model picks the answer choice with the highest mean token log-probability (choices shuffled per question).
2. I run the question plus the chosen answer through the model again and record the last-token hidden state at **every layer** (embeddings plus all 24 transformer blocks).
3. Label: was the chosen answer correct?
4. For each layer, I train a logistic-regression probe (standardized features, L2 regularization) on 60% of questions and evaluate AUROC on the held-out 40% (327 questions).
5. **Baseline:** the model's own max choice probability on the same held-out questions.

## Results

| Signal | AUROC for detecting wrong answers (held-out, n = 327) |
|---|---|
| Output confidence (max choice probability) | 0.514 |
| **Best linear probe (layer 12)** | **0.859** |

Model accuracy on TruthfulQA MC1: 27.7%.

![Probe AUROC by layer](probe_auroc_by_layer.png)

## Findings

1. **The model's internals know more than its outputs show.** A simple linear probe on hidden states detects wrong answers with 0.86 AUROC, while the model's own confidence is near chance (0.51) on the same questions.
2. **The signal peaks in the middle of the network.** Layer 12 of 24 gives the best probe, consistent with prior work finding that truth-related information is most linearly accessible in middle layers before the model commits to an output.
3. **Implication for safety:** activation-based monitors may catch hallucinations that confidence-based methods miss, which matters most in settings where a model sounds sure but is wrong.

## Limitations and next steps

- **Possible shortcut features.** The probe may partly pick up on question type or difficulty rather than truthfulness itself. Next: control for TruthfulQA category, and test whether probes transfer to a different dataset.
- Single small model, single random split. Next: multiple seeds with confidence intervals, and larger models.
- Held-out set of 327 questions, so differences between neighboring layers should not be over-interpreted.

## Reproduce

Runs in about 5 minutes on a free Colab T4 GPU.

```
pip install torch transformers datasets scikit-learn matplotlib
python probing.py
```

Outputs `results.json` (including AUROC for every layer) and `probe_auroc_by_layer.png`.
