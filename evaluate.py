"""
Standalone evaluation script for DyFormer-FER.

Usage:
  python scripts/evaluate.py \
    --checkpoint outputs/DFEW-.../model_best.pth \
    --dataset DFEW --fold 1 --gpu_ids 0
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np
import seaborn
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    confusion_matrix, classification_report,
)

from options import Options
from models import create_model
from datasets import create_dataloader


EMOTIONS = ["Happy", "Sad", "Neutral", "Angry", "Surprise", "Disgust", "Fear"]


def evaluate(args, checkpoint_path: str):
    device = torch.device(
        f"cuda:{args.gpu_ids[0]}" if args.gpu_ids else "cpu"
    )

    # Load model
    model = create_model(args)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()

    # Data
    loader = create_dataloader(args, "test")

    all_pred, all_target = [], []
    with torch.no_grad():
        for images, target in loader:
            images = images.to(device)
            logits = model(images)
            preds  = torch.argmax(logits, dim=1).cpu().numpy()
            all_pred.extend(preds)
            all_target.extend(target.numpy())

    wa  = accuracy_score(all_target, all_pred)
    ua  = balanced_accuracy_score(all_target, all_pred)
    cm  = confusion_matrix(all_target, all_pred)
    report = classification_report(
        all_target, all_pred, target_names=EMOTIONS, digits=4
    )

    print(f"\n{'='*55}")
    print(f"  DyFormer Evaluation Results")
    print(f"{'='*55}")
    print(f"  WA  (Weighted Accuracy) : {wa:.2%}")
    print(f"  UA  (Unweighted Accuracy): {ua:.2%}")
    print(f"{'='*55}")
    print("\nPer-class Report:")
    print(report)

    # Normalised confusion matrix heatmap
    cm_norm = (cm / cm.sum(axis=1, keepdims=True))
    fig, ax = plt.subplots(figsize=(8, 6))
    seaborn.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="rocket_r",
        xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=ax,
    )
    ax.set_title("DyFormer Confusion Matrix (normalised)")
    fig.tight_layout()
    out = os.path.join(os.path.dirname(checkpoint_path), "eval_confusion.png")
    fig.savefig(out, dpi=150)
    print(f"\nConfusion matrix saved → {out}")


if __name__ == "__main__":
    args = Options().parse()
    import argparse
    extra = argparse.ArgumentParser()
    extra.add_argument("--checkpoint", required=True)
    extra_args, _ = extra.parse_known_args()
    evaluate(args, extra_args.checkpoint)
