"""
DyFormer-FER — Entry Point

Usage:
  # Train on DFEW fold 1
  python main.py --dataset DFEW --fold 1 --gpu_ids 0 --epochs 150

  # Resume training
  python main.py --dataset DFEW --fold 1 --resume outputs/DFEW-.../model_latest.pth

  # Train on FERV39K
  python main.py --dataset FERV39K --gpu_ids 0,1 --batch_size 32
"""

from options import Options
from solver import Solver


def main():
    args   = Options().parse()
    solver = Solver(args)
    best_wa, best_ua = solver.run()
    print(f"\nTraining complete.  Best WA: {best_wa:.2%}  Best UA: {best_ua:.2%}")


if __name__ == "__main__":
    main()
