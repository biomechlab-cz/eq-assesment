# EMG Exercise Quality Assessment

Reproduction code for multi-task exercise recognition and fine-grained movement quality assessment from wearable sEMG + IMU signals.

## Dataset

The 200 Hz sEMG + IMU dataset (20 healthy adults, 6 exercises) is hosted on Mendeley Data:

> Kotolova et al. (2025). *Wearable EMG and IMU data from short structured exercise sessions in confined space.* Mendeley Data, V1. https://doi.org/10.17632/kbb46m8j9k.1

Download and extract under `data/raw/nas/<participant_id>/`.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt   # Linux/macOS
```

Tested with Python 3.11 + PyTorch 2.10 (CUDA 13) on a single NVIDIA RTX 5090.

## Layout

```
scripts/preprocess.py                    # raw -> windowed/features/synergy pickles
utils/                                   # datasets, training loops, XAI helpers
  baseline_training.py                   # v1 multi-task baseline (signal + features)
  focal_training.py                      # + focal loss & per-criterion threshold tuning
  multimodal_training.py                 # + image modality (4-path)
  proposed_training.py                   # final 3-path model with all innovations
  models/{baseline,focal,multimodal,proposed}.py
experiments/                             # one driver script per pipeline step
plots/plots.ipynb                        # produces all three publication figures
plots/data/{stats,efficiency,xai}_results.json   # numerical inputs for the plots
```

## Pipeline

| Step | Command | Output |
|------|---------|--------|
| 1. Preprocess | `python scripts/preprocess.py` | `data/processed/{windowed,features,synergy,images}_{1..5}s.pkl` |
| 2. Train baseline (v1) | `python experiments/train_baseline.py` | `experiments/results/baseline_*.json` |
| 3. Train focal (v2) | `python experiments/train_focal.py` | `experiments/results/focal_*.json` |
| 4. Train multimodal (v3) | `python experiments/train_multimodal.py` | `experiments/results/multimodal_*.json` |
| 5. Train proposed (v4) | `python experiments/train_proposed.py` | `experiments/results/proposed_*.json` |
| 6. Ablation | `python experiments/ablation.py` | `experiments/results/ablation_*.json` |
| 7. Statistics | `python experiments/statistical_analysis.py` | `experiments/results/stats_results.json` |
| 8. Efficiency | `python experiments/efficiency_analysis.py` | `experiments/results/efficiency_results.json` |
| 9. XAI | `python experiments/run_xai.py` | `experiments/results/xai_results.json` |
| 10. Figures | `jupyter nbconvert --to notebook --execute plots/plots.ipynb` | `plots/fig_{results,ablation,interpretability}.pdf` |

After step 9, copy the three result JSONs into `plots/data/` so the notebook can pick them up:

```bash
cp experiments/results/{stats,efficiency,xai}_results.json plots/data/
```

Steps 2–5 each take several hours of GPU time (LOSO × 19 folds × multiple windows/α). Steps 7–9 finish in seconds since they only summarize the JSON outputs from the training stage.

## Model variants (in order of progressive improvement)

| Variant | Modalities | Key additions |
|---------|------------|---------------|
| **baseline** | signal + features | Dual-path multi-task with cross-entropy + masked BCE |
| **focal** | signal + features | + focal loss, per-criterion threshold tuning, augmentation |
| **multimodal** | signal + features + synergy + image | + image (RP+GASF+GADF) modality (4-path) |
| **proposed** | signal + features + synergy | + multi-granularity patches, gated fusion, contrastive pretraining, synergy deviation features (3-path final architecture, 609K parameters) |
