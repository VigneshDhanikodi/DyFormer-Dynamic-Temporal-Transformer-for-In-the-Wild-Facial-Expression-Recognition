# DyFormer: Dynamic Temporal Transformer for In-the-Wild Facial Expression Recognition

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" />
  <img src="https://img.shields.io/badge/Task-Dynamic%20FER-purple?style=flat-square" />
  <img src="https://img.shields.io/badge/Datasets-DFEW%20%7C%20FERV39K-orange?style=flat-square" />
</p>

---

## Abstract

**DyFormer** is a novel video-based facial expression recognition (FER) framework that addresses the core challenge of modelling the *dynamic*, *temporally irregular* nature of spontaneous human expressions in unconstrained environments. Building upon the Multiple Instance Learning (MIL) paradigm of M3DFEL, DyFormer introduces four tightly integrated architectural innovations: (1) **Temporal Pyramid Multi-Instance Learning (TP-MIL)** for hierarchical multi-scale temporal aggregation; (2) **Emotion-Contrastive Prototype Attention (ECPA)** for injecting class-level semantic priors into frame-level representations; (3) **Adaptive Temporal Gating (ATG)** for suppressing non-expressive frames using joint local-global context; and (4) a **Multi-Scale Convolutional Aggregator (MSCA)** with dilated convolutions to capture short-, mid-, and long-range temporal dynamics. Training is guided by a composite objective combining an Intensity-Aware Loss (IAL), a novel **Temporal Consistency Loss (TCL)**, and a **Prototype Contrastive Loss (PCL)**.

---

## Table of Contents

- [Key Contributions](#key-contributions)
- [Architecture Overview](#architecture-overview)
- [Novel Components](#novel-components)
- [Loss Functions](#loss-functions)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Datasets](#datasets)
- [Training](#training)
- [Evaluation](#evaluation)
- [Configuration Reference](#configuration-reference)
- [Citation](#citation)

---

## Key Contributions

| # | Contribution | Description |
|---|---|---|
| 1 | **TP-MIL** | Hierarchical MIL aggregation at 3 temporal granularities (fine / mid / coarse), replacing a single fixed bag size with a multi-scale pyramid |
| 2 | **ECPA** | Cross-attention mechanism where learnable emotion prototypes act as keys and values, enriching frame features with class-discriminative semantics |
| 3 | **ATG** | Frame-wise soft gate conditioned on both local instance context and global clip summary, suppressing ambiguous or non-expressive frames prior to aggregation |
| 4 | **MSCA** | Dilated 1-D convolutional aggregator at scales {1, 2, 4} with learned fusion weights, replacing the single-scale convolution used in M3DFEL |
| 5 | **TCL** | Temporal Consistency Loss that penalises abrupt cosine-distance jumps between adjacent bag embeddings, encouraging smooth expression transitions |
| 6 | **PCL** | Prototype Contrastive Loss using margin-based cosine similarity to pull each sample towards its GT emotion prototype and repel the hardest negative |

---

## Architecture Overview

```
Input Clip  [B, T, 3, 112, 112]
      │
      ▼
┌─────────────────────────────┐
│  R3D-18 Backbone            │  3-D ResNet-18, pre-trained on Kinetics
│  (per-instance encoding)    │  → instance features  [B, bag_size, 512]
└────────────┬────────────────┘       frame features [B, T, 512]
             │
      ▼
┌─────────────────────────────┐
│  Adaptive Temporal Gating   │  σ( MLP([instance ; global_avg]) )
│  (ATG)                      │  Suppresses non-expressive instances
└────────────┬────────────────┘
             │
      ▼
┌─────────────────────────────┐
│  Emotion Prototype Attention │  Cross-attention:  Q=frames, K/V=prototypes
│  (ECPA)                      │  Injects class-level semantic priors
└────────────┬────────────────┘
             │
      ▼
┌─────────────────────────────┐
│  Temporal Pyramid MIL       │  Bi-LSTM + MHSA at 3 temporal scales
│  (TP-MIL)                   │  Fuses coarse / mid / fine representations
└────────────┬────────────────┘  → fused clip vector  [B, 1024]
             │
      ▼
┌─────────────────────────────┐
│  Linear Classifier          │  LayerNorm → Dropout(0.3) → Linear
└────────────┬────────────────┘
             │
      ▼
  Logits  [B, 7]
```

---

## Novel Components

### 1. Temporal Pyramid Multi-Instance Learning (TP-MIL)

Standard MIL-based FER methods aggregate features at a single fixed temporal granularity. TP-MIL constructs a **three-level pyramid** from the same input clip:

| Level | Bag Size | Instance Length | Captures |
|---|---|---|---|
| Fine | `T / il` | `il` frames | Short apex expressions |
| Mid | `T / (2·il)` | `2·il` frames | Mid-range transitions |
| Coarse | 1 | Full clip | Global affective arc |

Each level is processed independently by a **Bi-LSTM + Multi-Head Self-Attention** block with Dynamic Multi-Instance Normalization (DMIN). The three outputs are concatenated and projected back to a single `[B, 1024]` representation via a learnable fusion layer.

### 2. Emotion-Contrastive Prototype Attention (ECPA)

ECPA applies cross-attention where learnable per-class prototype vectors `[C, proto_dim]` serve as **keys and values**, and the current sequence features serve as **queries**. This enables each frame to actively retrieve semantic information from whichever emotion prototype it best matches, effectively conditioning temporal modelling on class identity without requiring ground-truth labels at inference time.

### 3. Adaptive Temporal Gating (ATG)

Each instance is assigned a scalar gate score in `[0, 1]` via:
```
gate_i = σ( MLP( [instance_i ; mean_pool(all instances)] ) )
```
By jointly conditioning on both the *local* instance embedding and the *global* clip-level summary, ATG can suppress frames that are either occluded, blurred, or temporally isolated from the primary expression event.

### 4. Multi-Scale Convolutional Aggregator (MSCA)

Dilated 1-D convolutions at dilation rates `{1, 2, 4}` capture temporal structure at different receptive field sizes. Their outputs are fused using softmax-normalised learned scale weights, allowing the model to adaptively emphasise the most informative temporal scale for a given sequence.

---

## Loss Functions

DyFormer is trained with a combined objective:

```
L = L_IAL  +  λ_TCL · L_TCL  +  λ_PCL · L_PCL
```

| Loss | Symbol | Default Weight | Description |
|---|---|---|---|
| Intensity-Aware Loss | `L_IAL` | 1.0 (base) | CE + hard-negative focusing on the most confusable class |
| Temporal Consistency Loss | `L_TCL` | 0.05 | Penalises large cosine-distance jumps between adjacent bag embeddings |
| Prototype Contrastive Loss | `L_PCL` | 0.10 | Margin-based cosine loss pulling samples to GT prototypes |

Label smoothing (`ε = 0.1`) is applied within `L_IAL` for improved calibration.

---

## Repository Structure

```
dyformer/
├── main.py                  # Entry point: parse args → Solver.run()
├── options.py               # All CLI arguments and path resolution
├── solver.py                # Training loop, validation, checkpointing
├── evaluate.py              # Standalone evaluation + confusion matrix
├── utils.py                 # DMIN, CosineLR scheduler, AverageMeter
│
├── models/
│   ├── __init__.py          # create_model() factory
│   └── dyformer.py          # Full DyFormer model definition
│       ├── AdaptiveTemporalGating
│       ├── EmotionPrototypeAttention
│       ├── MultiScaleAggregatorFull
│       ├── TemporalPyramidMIL
│       └── DyFormer
│
├── datasets/
│   ├── __init__.py          # create_dataloader() factory
│   └── dataset.py           # DFEWDataset, FERV39KDataset
│
└── src/
    └── losses.py            # IntensityAwareLoss, TCL, PCL, DyFormerLoss
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-org>/dyformer.git
cd dyformer

# 2. Create and activate a conda environment
conda create -n dyformer python=3.10 -y
conda activate dyformer

# 3. Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 4. Install remaining dependencies
pip install timm einops seaborn matplotlib scikit-learn
```

**Requirements summary:**

| Package | Tested Version |
|---|---|
| Python | 3.8 – 3.11 |
| PyTorch | ≥ 2.0 |
| torchvision | ≥ 0.15 |
| timm | ≥ 0.9 |
| einops | ≥ 0.7 |
| scikit-learn | ≥ 1.3 |
| seaborn | ≥ 0.13 |

---

## Datasets

### DFEW (Dynamic Facial Expression in the Wild)

DFEW is a large-scale in-the-wild video FER dataset containing 16,372 video clips across 7 emotion categories annotated with single labels.

1. Download DFEW from the [official repository](https://dfew-dataset.github.io/).
2. Extract clips to: `<data_root>/DFEW/Clip/clip_224×224/`
3. Place annotation CSVs in: `<data_root>/DFEW/EmoLabel_DataSplit/`
   - Train: `train(single-labeled)/set_<fold>.csv`
   - Test: `test(single-labeled)/set_<fold>.csv`

### FERV39K

FERV39K is a large-scale dataset for dynamic FER with 38,935 video clips covering 22 real-world scenes.

1. Download FERV39K from the [official page](https://wangyanckxx.github.io/Proj_CVPR2022_FERV39k.html).
2. Extract to: `<data_root>/FERV39K/`
3. Place CSVs in: `<data_root>/FERV39K/4_setups/All_scenes/`
   - `train_All.csv` / `test_All.csv`

**Emotion categories (both datasets):**

`Happy · Sad · Neutral · Angry · Surprise · Disgust · Fear`

---

## Training

### DFEW (5-fold cross-validation)

```bash
# Train fold 1 on a single GPU
python main.py \
  --dataset DFEW \
  --fold 1 \
  --data_root /data/ \
  --gpu_ids 0 \
  --epochs 150 \
  --batch_size 16

# Train fold 1 on multiple GPUs
python main.py \
  --dataset DFEW \
  --fold 1 \
  --gpu_ids 0,1,2,3 \
  --batch_size 64

# Resume from checkpoint
python main.py \
  --dataset DFEW \
  --fold 1 \
  --resume outputs/DFEW-[MM-DD]-[HH:MM]/model_latest.pth
```

### FERV39K

```bash
python main.py \
  --dataset FERV39K \
  --data_root /data/ \
  --gpu_ids 0,1 \
  --batch_size 32 \
  --epochs 150
```

**Key training outputs** (saved to `outputs/<run_name>/`):

| File | Description |
|---|---|
| `model_latest.pth` | Checkpoint from the most recent epoch |
| `model_best.pth` | Best checkpoint by max(WA, UA) |
| `cm_epoch<N>.png` | Confusion matrix heatmap at best epoch |
| `log.txt` | Full training log (per-epoch metrics) |

---

## Evaluation

Run standalone evaluation on a saved checkpoint:

```bash
python evaluate.py \
  --checkpoint outputs/DFEW-.../model_best.pth \
  --dataset DFEW \
  --fold 1 \
  --gpu_ids 0
```

The script reports:

- **WA** — Weighted Accuracy (overall accuracy)
- **UA** — Unweighted Accuracy (macro-averaged accuracy across classes)
- Per-class precision, recall, and F1-score
- Normalised confusion matrix saved to `eval_confusion.png`

---

## Configuration Reference

| Argument | Default | Description |
|---|---|---|
| `--dataset` | `DFEW` | Dataset: `DFEW` or `FERV39K` |
| `--fold` | `1` | DFEW fold index (1–5) |
| `--data_root` | `/data/` | Root directory containing dataset folders |
| `--gpu_ids` | `0` | Comma-separated GPU IDs (e.g., `0,1,2`) |
| `--epochs` | `150` | Total training epochs |
| `--batch_size` | `16` | Batch size per step |
| `--num_frames` | `16` | Frames sampled per clip |
| `--instance_length` | `4` | Frames per MIL instance (fine granularity) |
| `--crop_size` | `112` | Spatial crop size (px) |
| `--lr` | `5e-4` | Peak learning rate (AdamW) |
| `--warmup_epochs` | `20` | Linear warm-up duration |
| `--label_smoothing` | `0.1` | Label smoothing ε for IAL |
| `--ial_lam` | `0.10` | IAL hard-negative weighting λ |
| `--tcl_weight` | `0.05` | Temporal Consistency Loss weight |
| `--pcl_weight` | `0.10` | Prototype Contrastive Loss weight |
| `--seed` | `42` | Global random seed |

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{dyformer2024,
  title     = {DyFormer: Dynamic Temporal Transformer for In-the-Wild Facial Expression Recognition},
  author    = {<Authors>},
  booktitle = {<Conference/Journal>},
  year      = {2024},
}
```

This work builds upon **M3DFEL**:

```bibtex
@inproceedings{wang2023m3dfel,
  title     = {Rethinking the Learning Paradigm for Dynamic Facial Expression Recognition},
  author    = {Wang, Hanyang and Li, Bo and Wu, Shuang and Shen, Siyuan and Liu, Feng and Ding, Shouhong and Zhou, Aimin},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2023},
}
```

---

## License

This project is released under the [MIT License](LICENSE).

---

<p align="center">
  Made for advancing in-the-wild affective computing research.
</p>
