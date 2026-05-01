"""
Options for DyFormer-FER
Extends original M3DFEL options with:
  - TCL / PCL loss weights
  - Prototype dimension settings
  - Multi-scale conv dilation config
"""

import argparse
import datetime
import os


class Options:

    def __init__(self):
        super().__init__()

    def initialize(self) -> argparse.ArgumentParser:
        p = argparse.ArgumentParser(description="DyFormer-FER")

        # ── Basic ──────────────────────────────────────────────────────
        p.add_argument("--mode",       default="train", type=str)
        p.add_argument("--dataset",    default="DFEW",  type=str,
                       choices=["DFEW", "FERV39K"])
        p.add_argument("--gpu_ids",    default="0",     type=str)
        p.add_argument("--resume",     default=None,    type=str)
        p.add_argument("--start_epoch",default=0,       type=int)
        p.add_argument("--fold",       default="1",     type=str)
        p.add_argument("--seed",       default=42,      type=int)
        p.add_argument("--data_root",  default="/data/", type=str)

        # ── Data loading ───────────────────────────────────────────────
        p.add_argument("--workers",    default=8,  type=int)
        p.add_argument("--epochs",     default=150, type=int)
        p.add_argument("-b", "--batch_size", default=16, type=int)
        p.add_argument("--num_classes",default=7,  type=int)

        # ── Model ──────────────────────────────────────────────────────
        p.add_argument("--num_frames",      default=16, type=int)
        p.add_argument("--instance_length", default=4,  type=int)
        p.add_argument("--crop_size",       default=112, type=int)
        p.add_argument("--model",           default="dyformer", type=str)

        # ── Augmentation ───────────────────────────────────────────────
        p.add_argument("--random_sample", default=True,  type=bool)
        p.add_argument("--color_jitter",  default=0.4,   type=float)

        # ── Loss weights (NEW) ─────────────────────────────────────────
        p.add_argument("--label_smoothing", default=0.1, type=float)
        p.add_argument("--ial_lam",   default=0.10, type=float,
                       help="IAL weight (intensity-aware loss)")
        p.add_argument("--tcl_weight",default=0.05, type=float,
                       help="Temporal Consistency Loss weight")
        p.add_argument("--pcl_weight",default=0.10, type=float,
                       help="Prototype Contrastive Loss weight")

        # ── Optimizer ──────────────────────────────────────────────────
        p.add_argument("--lr",            default=5e-4,  type=float)
        p.add_argument("--weight_decay",  default=0.05,  type=float)
        p.add_argument("--eps",           default=1e-8,  type=float)
        p.add_argument("--momentum",      default=0.9,   type=float)

        # ── Scheduler ──────────────────────────────────────────────────
        p.add_argument("--lr_scheduler",  default="cosine", type=str)
        p.add_argument("--warmup_epochs", default=20,   type=int)
        p.add_argument("--min_lr",        default=5e-6, type=float)
        p.add_argument("--warmup_lr",     default=0.0,  type=float)

        return p

    def parse(self, args_list=None):
        parser = self.initialize()
        args   = parser.parse_args(args=args_list if args_list is not None else [])

        # GPU ids
        str_ids     = args.gpu_ids.split(",")
        args.gpu_ids = [int(x) for x in str_ids if int(x) >= 0]

        # Output directory
        ts = datetime.datetime.now().strftime("-[%m-%d]-[%H:%M]")
        args.name        = args.dataset + ts
        args.output_path = os.path.join("outputs", args.name)
        os.makedirs(args.output_path, exist_ok=True)

        # Dataset CSV paths
        if args.dataset == "DFEW":
            base = os.path.join(args.data_root, "DFEW",
                                "EmoLabel_DataSplit")
            args.train_dataset = os.path.join(
                base, "train(single-labeled)", "set_X.csv")
            args.test_dataset  = os.path.join(
                base, "test(single-labeled)",  "set_X.csv")

        elif args.dataset == "FERV39K":
            base = os.path.join(args.data_root, "FERV39K",
                                "4_setups", "All_scenes")
            args.train_dataset = os.path.join(base, "train_All.csv")
            args.test_dataset  = os.path.join(base, "test_All.csv")

        # Replace fold placeholder
        args.train_dataset = args.train_dataset.replace("X", args.fold)
        args.test_dataset  = args.test_dataset.replace("X",  args.fold)

        print(f"  batch_size : {args.batch_size}")
        print(f"  fold       : {args.fold}")
        print(f"  gpu_ids    : {args.gpu_ids}")
        print(f"  output     : {args.output_path}")
        return args
