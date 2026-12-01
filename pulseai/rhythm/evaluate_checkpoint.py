"""Reproduce checkpoint metrics using the saved recording split."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from .dataset import download_archive, read_record
from .evaluate import evaluate
from .inference import load_checkpoint
from .model import LABELS, recording_batch
from .preprocess import preprocess


def plot_matrix(matrix, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Normal", "AFib", "Other", "Noisy"]
    fig, ax = plt.subplots(figsize=(6.5, 5.0), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(map(max, matrix)))
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > max(map(max, matrix)) / 2 else "#12304a", fontsize=13)
    ax.set(xticks=range(4), yticks=range(4), xticklabels=names, yticklabels=names,
           xlabel="Model prediction", ylabel="Reference label", title="PulseAI · Challenge 2017 archived holdout")
    fig.savefig(target, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def reproduce(archive_path, checkpoint, reference, out):
    torch.set_num_threads(4)
    saved = json.loads(reference.read_text())
    model, config = load_checkpoint(checkpoint)
    if tuple(saved["labels"]) != LABELS or saved["preprocessing"] != asdict(config):
        raise ValueError("Saved labels or preprocessing do not match the checkpoint.")
    partitions = saved["records"]
    members = [item for ids in partitions.values() for item in ids]
    if len(set(members)) != len(members):
        raise ValueError("The saved split contains repeated recording IDs.")
    ids = partitions["test"]
    predicted, labels = [], []
    with ZipFile(download_archive(archive_path)) as archive:
        files = {Path(name).name: name for name in archive.namelist()}
        truth = dict(csv.reader(archive.read(files["REFERENCE.csv"]).decode("utf-8-sig").splitlines()))
        for start in range(0, len(ids), 64):
            batch = ids[start:start + 64]
            inputs = []
            for name in batch:
                raw, rate = read_record(archive, files, name)
                _, normalized = preprocess(raw, rate, config)
                inputs.append(torch.from_numpy(normalized))
                labels.append(LABELS.index(truth[name]))
            predicted.extend(model(*recording_batch(inputs)).argmax(1).tolist())
    metrics = evaluate(labels, predicted)
    if metrics != saved["held_out"]:
        raise ValueError(f"Reproduced metrics differ from the saved evaluation: {metrics}")
    out.mkdir(parents=True, exist_ok=True)
    report = {"dataset": saved["dataset"], "reference_labels": "Archive REFERENCE.csv (v2)",
              "n": len(ids), "label_order": LABELS, "preprocessing": asdict(config),
              "reference_counts": dict(Counter(LABELS[i] for i in labels)),
              "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
              "matches_saved_holdout": True, **metrics}
    (out / "checkpoint_evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_matrix(metrics["confusion_matrix"], out / "confusion_matrix.png")
    print(f"Reproduced {len(ids)} records · macro F1 {metrics['macro_f1']:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/challenge2017.zip"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/rhythm_model.pt"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/rhythm_evaluation.json"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    reproduce(args.archive, args.checkpoint, args.reference, args.out)
