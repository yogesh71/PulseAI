"""Train the recording-level CNN. Run with python -m pulseai.rhythm.train."""

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import download_archive, load_records
from .evaluate import evaluate
from .model import LABELS, MODEL_VERSION, RhythmCNN, recording_batch
from .preprocess import Preprocessing


def collate(rows):
    waves, labels = zip(*rows)
    batch, lengths = recording_batch(waves)
    return batch, lengths, torch.tensor(labels, dtype=torch.long)


def predict(model, loader):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(x, length).argmax(1) for x, length, _ in loader]).numpy()


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    config = Preprocessing()
    archive = download_archive(args.archive)
    waves, labels, ids, duplicates, rejected = load_records(archive, config)
    remaining, test = train_test_split(np.arange(len(ids)), test_size=0.15, stratify=labels, random_state=args.seed)
    train_ids, valid = train_test_split(remaining, test_size=0.15 / 0.85, stratify=labels[remaining],
                                        random_state=args.seed + 1)
    split = {"train": train_ids, "validation": valid, "test": test}
    loaders = {
        name: DataLoader([(torch.from_numpy(waves[i]), labels[i]) for i in indices],
                         batch_size=args.batch_size, shuffle=name == "train", collate_fn=collate)
        for name, indices in split.items()
    }
    print(f"Loaded {len(ids)} usable recordings ({len(duplicates)} duplicates, {len(rejected)} rejected).", flush=True)
    weights = torch.from_numpy((len(train_ids) / (len(LABELS) * np.bincount(labels[train_ids]))).astype(np.float32))
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    model = RhythmCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best, best_state, history = -1., None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, length, y in loaders["train"]:
            optimizer.zero_grad()
            loss = loss_fn(model(x, length), y)
            loss.backward()
            optimizer.step()
        score = evaluate(labels[valid], predict(model, loaders["validation"]))["macro_f1"]
        history.append({"epoch": epoch, "validation_macro_f1": score})
        print(f"Epoch {epoch:02d} · validation macro F1 {score:.4f}", flush=True)
        if score > best:
            best, best_state, best_epoch = score, deepcopy(model.state_dict()), epoch
    model.load_state_dict(best_state)
    report = {
        "dataset": "PhysioNet/CinC Challenge 2017 v1.0.0 public training archive / REFERENCE.csv",
        "split_method": "Stratified by recording after exact waveform deduplication. Patient IDs unavailable.",
        "labels": LABELS, "seed": args.seed, "selected_epoch": best_epoch,
        "batch_size": args.batch_size, "learning_rate": args.lr, "preprocessing": asdict(config),
        "class_weights": weights.tolist(), "history": history, "duplicates": duplicates, "rejected": rejected,
        "records": {name: [ids[i] for i in indices] for name, indices in split.items()},
        "split_class_counts": {name: np.bincount(labels[indices], minlength=len(LABELS)).tolist()
                               for name, indices in split.items()},
        "validation": evaluate(labels[valid], predict(model, loaders["validation"])),
        "held_out": evaluate(labels[test], predict(model, loaders["test"])),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = {"version": MODEL_VERSION, "labels": LABELS, "preprocessing": asdict(config), "weights": best_state}
    temporary = args.out / "rhythm_model.pt.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(args.out / "rhythm_model.pt")
    (args.out / "rhythm_evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["held_out"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/challenge2017.zip"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("Epochs, batch size, threads and learning rate must be positive.")
    train(args)
