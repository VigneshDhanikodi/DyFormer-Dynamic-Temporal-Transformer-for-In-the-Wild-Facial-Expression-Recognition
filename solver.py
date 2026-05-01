"""
Solver for DyFormer-FER
Handles training, validation, checkpointing, and evaluation.
Uses the combined DyFormerLoss (IAL + TCL + PCL).
"""

import torch
import torch.nn as nn
import time
import os
import seaborn
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix

from models import create_model
from datasets import create_dataloader
from utils import build_scheduler, AverageMeter
from src.losses import DyFormerLoss


class Solver:
    def __init__(self, args):
        super().__init__()
        self.args     = args
        self.log_path = os.path.join(args.output_path, "log.txt")
        self.emotions = ["Hap", "Sad", "Neu", "Ang", "Sur", "Dis", "Fea"]
        self.best_wa  = 0.0
        self.best_ua  = 0.0

        # ── Device ────────────────────────────────────────────────────────
        if len(args.gpu_ids) > 0:
            torch.cuda.set_device(args.gpu_ids[0])
        self.device = torch.device(
            f"cuda:{args.gpu_ids[0]}" if args.gpu_ids else "cpu"
        )

        # ── Seed ──────────────────────────────────────────────────────────
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        torch.backends.cudnn.deterministic = True

        # ── Model ─────────────────────────────────────────────────────────
        self.model = create_model(args)
        if len(args.gpu_ids) > 1:
            self.model = nn.DataParallel(self.model, args.gpu_ids)
        self.model.to(self.device)

        # ── Data ──────────────────────────────────────────────────────────
        self.train_loader = create_dataloader(args, "train")
        self.test_loader  = create_dataloader(args, "test")

        # ── Loss ──────────────────────────────────────────────────────────
        self.criterion = DyFormerLoss(
            num_classes=args.num_classes,
            label_smoothing=args.label_smoothing,
            ial_lam=args.ial_lam,
            tcl_weight=args.tcl_weight,
            pcl_weight=args.pcl_weight,
            feat_dim=1024,
        ).to(self.device)

        # ── Optimizer / Scheduler ─────────────────────────────────────────
        self.optimizer = torch.optim.AdamW(
            list(self.model.parameters()) + list(self.criterion.parameters()),
            lr=args.lr, eps=args.eps, weight_decay=args.weight_decay,
        )
        self.scheduler = build_scheduler(args, self.optimizer,
                                         len(self.train_loader))

        # ── Resume ────────────────────────────────────────────────────────
        if args.resume:
            ckpt = torch.load(args.resume, map_location=self.device)
            self.args.start_epoch = ckpt["epoch"] + 1
            self.best_wa = ckpt["best_wa"]
            self.best_ua = ckpt["best_ua"]
            self.model.load_state_dict(ckpt["state_dict"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            print(f"=> Resumed from '{args.resume}' (epoch {ckpt['epoch']})")

    # ──────────────────────────────────────────────────────────────────────
    #  Main training loop
    # ──────────────────────────────────────────────────────────────────────

    def run(self):
        for epoch in range(self.args.start_epoch, self.args.epochs):
            header = f"{'='*20} Epoch {epoch:03d} {'='*20}"
            self._log(header)
            print(header)

            t0 = time.time()
            train_acc, train_loss = self.train(epoch)
            val_acc,   val_loss   = self.validate(epoch)

            is_best = (val_acc[0] > self.best_wa) or (val_acc[1] > self.best_ua)
            self.best_wa = max(val_acc[0], self.best_wa)
            self.best_ua = max(val_acc[1], self.best_ua)

            self._save({"epoch": epoch,
                        "state_dict": self.model.state_dict(),
                        "best_wa": self.best_wa,
                        "best_ua": self.best_ua,
                        "optimizer": self.optimizer.state_dict(),
                        "args": self.args}, is_best)

            msg = self._acc_msg(epoch, train_acc, train_loss,
                                val_acc, val_loss,
                                self.best_wa, self.best_ua,
                                time.time() - t0)
            self._log(msg)
            print(msg)

            if is_best:
                cm_msg = self._confusion_msg(val_acc[2])
                self._log(cm_msg)
                print(cm_msg)
                self._save_heatmap(val_acc[2], epoch)

        return self.best_wa, self.best_ua

    # ──────────────────────────────────────────────────────────────────────
    #  Train one epoch
    # ──────────────────────────────────────────────────────────────────────

    def train(self, epoch: int):
        self.model.train()
        loss_meter = AverageMeter("train_loss")
        all_pred, all_target = [], []

        for i, (images, target) in enumerate(self.train_loader):
            print(f"  Train {epoch}: {i+1}/{len(self.train_loader)}", end="\r")

            images = images.to(self.device)
            target = target.to(self.device)

            # Forward
            logits = self.model(images)

            # Compute combined loss
            # Retrieve bag features for TCL (hook into TP-MIL output)
            # For simplicity, pass None for auxiliary features here;
            # advanced users can hook into forward() to capture them.
            loss = self.criterion(
                logits=logits,
                targets=target,
                bag_features=None,     # wire up via forward hook for full TCL
                clip_features=None,    # wire up via forward hook for full PCL
            )

            pred   = torch.argmax(logits, dim=1).cpu().numpy()
            target_np = target.cpu().numpy()
            all_pred.extend(pred)
            all_target.extend(target_np)
            loss_meter.update(loss.item())

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()
            self.scheduler.step_update(epoch * len(self.train_loader) + i)

        wa  = accuracy_score(all_target, all_pred)
        ua  = balanced_accuracy_score(all_target, all_pred)
        return [wa, ua], loss_meter.avg

    # ──────────────────────────────────────────────────────────────────────
    #  Validate one epoch
    # ──────────────────────────────────────────────────────────────────────

    def validate(self, epoch: int):
        self.model.eval()
        loss_meter = AverageMeter("val_loss")
        ce_loss    = nn.CrossEntropyLoss()
        all_pred, all_target = [], []

        with torch.no_grad():
            for i, (images, target) in enumerate(self.test_loader):
                print(f"  Val   {epoch}: {i+1}/{len(self.test_loader)}", end="\r")

                images = images.to(self.device)
                target = target.to(self.device)

                logits = self.model(images)
                loss   = ce_loss(logits, target)

                pred   = torch.argmax(logits, dim=1).cpu().numpy()
                loss_meter.update(loss.item())
                all_pred.extend(pred)
                all_target.extend(target.cpu().numpy())

        wa  = accuracy_score(all_target, all_pred)
        ua  = balanced_accuracy_score(all_target, all_pred)
        cm  = confusion_matrix(all_target, all_pred)
        return [wa, ua, cm], loss_meter.avg

    # ──────────────────────────────────────────────────────────────────────
    #  Helpers
    # ──────────────────────────────────────────────────────────────────────

    def _save(self, state: dict, is_best: bool):
        path_latest = os.path.join(self.args.output_path, "model_latest.pth")
        torch.save(state, path_latest)
        if is_best:
            path_best = os.path.join(self.args.output_path, "model_best.pth")
            torch.save(state, path_best)

    def _save_heatmap(self, cm: np.ndarray, epoch: int):
        cm_norm = (cm / cm.sum(axis=1, keepdims=True)).tolist()
        fig_path = os.path.join(self.args.output_path, f"cm_epoch{epoch}.png")
        ax = seaborn.heatmap(
            cm_norm,
            xticklabels=self.emotions,
            yticklabels=self.emotions,
            cmap="rocket_r", annot=True, fmt=".2f",
        )
        ax.get_figure().savefig(fig_path, bbox_inches="tight")
        plt.close()

    def _log(self, msg: str):
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")

    def _acc_msg(self, epoch, train_acc, train_loss,
                 val_acc, val_loss, best_wa, best_ua, elapsed):
        return (
            f"\nEpoch {epoch:03d} | "
            f"Train  WA:{train_acc[0]:.2%}  UA:{train_acc[1]:.2%}  Loss:{train_loss:.4f}\n"
            f"         | "
            f"Val    WA:{val_acc[0]:.2%}  UA:{val_acc[1]:.2%}  Loss:{val_loss:.4f}\n"
            f"         | "
            f"Best   WA:{best_wa:.2%}  UA:{best_ua:.2%}  Time:{elapsed:.1f}s\n"
        )

    def _confusion_msg(self, cm: np.ndarray) -> str:
        msg = "Confusion Matrix:\n\t" + "\t".join(self.emotions) + "\n"
        for i, row in enumerate(cm):
            msg += self.emotions[i] + "\t" + "\t".join(str(v) for v in row) + "\n"
        return msg + "\n"
