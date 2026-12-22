import json
import os
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from src.data.examples import TEST, TRAIN
from src.perception.guard import Guardrail, normalize, rule


def metrics(y, p):
    a, b, c, _ = precision_recall_fscore_support(
        y, p, average="binary", zero_division=0
    )
    return {
        "precision": a,
        "recall": b,
        "f1": c,
        "matrix": confusion_matrix(y, p).tolist(),
    }


def main():
    set_seed(42)
    torch.set_num_threads(3)
    name = os.getenv("BERT", "cointegrated/rubert-tiny")
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    model.train()
    for epoch in range(10):
        order = torch.randperm(len(TRAIN)).tolist()
        for start in range(0, len(order), 8):
            texts, labels = zip(*(TRAIN[i] for i in order[start : start + 8]))
            x = tok(list(map(normalize, texts)), padding=True, return_tensors="pt")
            optimizer.zero_grad()
            loss = model(**x, labels=torch.tensor(labels)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    path = "models/guard"
    model.save_pretrained(path)
    tok.save_pretrained(path)
    guard = Guardrail(path)
    texts, labels = zip(*TEST)
    with torch.inference_mode():
        pred = (
            guard.model(**tok(list(texts), padding=True, return_tensors="pt"))
            .logits.argmax(-1)
            .tolist()
        )
    final = [int(not guard.predict(x).allowed) for x in texts]
    scores = {
        "rules": metrics(labels, [int(bool(rule(x))) for x in texts]),
        "bert": metrics(labels, pred),
        "combined": metrics(labels, final),
        "errors": [i for i, (a, b) in enumerate(zip(labels, final)) if a != b],
    }
    print(scores)
    Path("docs/guard.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    main()
