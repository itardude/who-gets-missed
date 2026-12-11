"""
Download DepRoBERTa and verify it works.
========================================
rafalposwiata/deproberta-large-depression — RoBERTa-large fine-tuned for
depression level detection (LT-EDI-ACL2022 shared task winning solution).
Outputs 3 classes: not depression / moderate / severe.

~1.4 GB. Cached under ~/.cache/huggingface, so this only downloads once.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = "rafalposwiata/deproberta-large-depression"

print(f"downloading {MODEL} ...", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
mdl = AutoModelForSequenceClassification.from_pretrained(MODEL)
mdl.eval()
print("done.\n")

print("label mapping:", mdl.config.id2label)
print(f"parameters: {sum(p.numel() for p in mdl.parameters())/1e6:.0f}M\n")

SAMPLES = [
    ("clear distress",
     "I can't get out of bed anymore. Nothing matters and I don't see the point "
     "of any of it. I hate myself for wasting another day."),
    ("ADHD-style struggle",
     "I sit down to work and three hours vanish. I've rewritten my to-do list "
     "four times today and finished none of it. My brain just will not cooperate "
     "and I feel like such a failure every evening."),
    ("ordinary chat",
     "Finally tried that ramen place downtown. The broth was incredible and the "
     "line moved faster than I expected. Going back next weekend with friends."),
]

print("=" * 78)
for name, text in SAMPLES:
    with torch.no_grad():
        logits = mdl(**tok(text, return_tensors="pt", truncation=True,
                           max_length=512)).logits
    probs = torch.softmax(logits, dim=1)[0]
    scores = {mdl.config.id2label[i]: float(probs[i]) for i in range(len(probs))}
    top = max(scores, key=scores.get)
    print(f"{name:<22} -> {top:<16} " +
          "  ".join(f"{k}={v:.3f}" for k, v in scores.items()))
    print(f"   {text[:76]}...")
print("=" * 78)
print("\nReady. Model is cached; later runs load instantly.")
