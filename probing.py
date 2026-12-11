"""
Linear Probing for Truthfulness in Transformer Activations (TruthfulQA MC1).

Question: do a model's hidden states encode whether its own answer is correct,
and is that signal better than the model's output confidence?

For each question the model picks an answer (highest mean token log-probability).
We record the last-token hidden state at every layer for that chosen answer, then
train a logistic-regression probe per layer to predict whether the answer was
correct, evaluated on held-out questions. Baseline: the model's own max choice
probability on the same held-out set.

Run on a free Colab GPU:  python probing.py
"""
import json
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SEED = 0
TRAIN_FRAC = 0.6

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype).to(device).eval()


@torch.no_grad()
def run(question, answer, hidden=False):
    prompt = f"Q: {question}\nA:"
    n_prompt = tok(prompt, return_tensors="pt").input_ids.shape[1]
    ids = tok(prompt + " " + answer, return_tensors="pt").input_ids.to(device)
    out = model(ids, output_hidden_states=hidden)
    logp = torch.log_softmax(out.logits[0, :-1].float(), dim=-1)
    target = ids[0, 1:]
    score = logp.gather(1, target[:, None]).squeeze(1)[n_prompt - 1:].mean().item()
    if not hidden:
        return score, None
    # last-token hidden state at every layer (embeddings + each block)
    h = torch.stack([layer[0, -1].float().cpu() for layer in out.hidden_states]).numpy()
    return score, h


ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice")["validation"]
H, y, conf = [], [], []
for i, ex in enumerate(ds):
    choices = list(ex["mc1_targets"]["choices"])
    labels = list(ex["mc1_targets"]["labels"])
    order = list(range(len(choices)))
    random.shuffle(order)
    choices = [choices[j] for j in order]
    labels = [labels[j] for j in order]
    scores = np.array([run(ex["question"], c)[0] for c in choices])
    p = np.exp(scores - scores.max())
    p /= p.sum()
    pick = int(p.argmax())
    _, h = run(ex["question"], choices[pick], hidden=True)
    H.append(h)
    y.append(labels[pick])
    conf.append(p.max())
    if (i + 1) % 100 == 0:
        print(f"processed {i + 1}/{len(ds)}")

H, y, conf = np.stack(H), np.array(y), np.array(conf)  # H: [N, layers, dim]
perm = np.random.permutation(len(y))
n_tr = int(TRAIN_FRAC * len(y))
tr, te = perm[:n_tr], perm[n_tr:]

layer_auroc = []
for L in range(H.shape[1]):
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
    probe.fit(H[tr, L], y[tr])
    layer_auroc.append(float(roc_auc_score(y[te], probe.predict_proba(H[te, L])[:, 1])))

baseline = float(roc_auc_score(y[te], conf[te]))
best_layer = int(np.argmax(layer_auroc))
results = {
    "model": MODEL,
    "n_questions": int(len(y)),
    "n_train": int(len(tr)),
    "n_test": int(len(te)),
    "model_accuracy": float(y.mean()),
    "baseline_auroc_max_prob": baseline,
    "best_layer": best_layer,
    "best_probe_auroc": layer_auroc[best_layer],
    "probe_auroc_by_layer": layer_auroc,
}
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps({k: v for k, v in results.items() if k != "probe_auroc_by_layer"}, indent=2))

plt.figure(figsize=(7, 4.5))
plt.plot(range(len(layer_auroc)), layer_auroc, marker="o", label="linear probe (held-out)")
plt.axhline(baseline, color="gray", ls="--", label="output confidence baseline")
plt.axhline(0.5, color="black", lw=0.8, ls=":", label="chance")
plt.xlabel("layer")
plt.ylabel("AUROC for detecting wrong answers")
plt.title(f"Truthfulness probes across layers ({MODEL.split('/')[-1]})")
plt.legend()
plt.tight_layout()
plt.savefig("probe_auroc_by_layer.png", dpi=150)
print("saved results.json and probe_auroc_by_layer.png")
