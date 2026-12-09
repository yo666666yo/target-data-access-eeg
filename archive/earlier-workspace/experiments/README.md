# Paper Experiments — `experiments/`

Supports the flagship paper described in `../IDEA_REPORT.md`:
**"Difficulty-Structured Multi-Task Learning with Uncertainty Weighting for Compact Cross-Subject EEG Decoding."**

## Files

| File | Role |
|---|---|
| `paper_runner.py` | Main training script for one `(variant, weighting, dataset, seed)` combination. Writes a structured JSON to `logs/`. |
| `mtl_weighting.py` | GradNorm, DWA, FixedWeight, Equal weighting schemes (Kendall is inherited from `train_multidecoder.MultiTaskLoss`). |
| `aux_baselines.py` | SingleTask / ReconstructionAux / MetricAux (SupCon) models — controls for auxiliary-task comparison. |
| `run_all.py` | Orchestrator that enumerates blocks A–E and optionally launches runs in parallel across GPUs. |
| `aggregate.py` | Collects per-run JSONs in `logs/` into paper-ready CSV tables and a markdown summary. |
| `schema.py` | Defines the schema-v2 log, protocol, source-provenance, and manifest validation boundary. |
| `official_bciciv_2a.py` | Explicit loader for the local official BCI Competition IV 2a GDF and `true_labels.zip` archives. |
| `intrinsic_dim.py` | Probe for claim C5 (MTL lowers encoder intrinsic dim). |

## Quick start

```bash
# Single pilot run (fastest way to sanity-check everything)
python experiments/paper_runner.py \
    --variant difficulty-mtl --weighting kendall \
    --dataset BNCI2014_001 --seed 0 --epochs 30 --max_subjects 3

# Full experiment matrix (5 blocks × 3 seeds × variants × datasets)
python experiments/run_all.py --all --parallel 4 --gpus 0 1 2 3

# Single block — useful during development
python experiments/run_all.py --block A --dataset BNCI2014_001 --parallel 2

# Aggregate into CSV tables + markdown summary
python experiments/aggregate.py --log_dir logs --out_dir results
```

## The leakage severity ladder

The audit's central claim is that a boundary crossing is not one thing: what the
held-out subject exposes, and whether labels are involved, changes the cost by
orders of magnitude. Each rung differs from `L0` in **exactly one** dimension.

| Rung | Flag | What the held-out subject exposes |
|---|---|---|
| `L0` clean | *(none)* | nothing |
| `LA` alignment | `--euclidean_alignment` | own trials, **no labels** (per-subject covariance whitening) |
| `L2` normalization | `--normalization pooled_all_subject_scaler` | own trials, **no labels** (pooled scaler statistics) |
| `L1` selection | `--legacy_loso` | **labels**, via checkpoint choice |
| `L3` split | `--split_level trial` | **labelled trials**, present in training |

`LA` is not a bug. Euclidean Alignment (He and Wu, 2020) is the standard
cross-subject motor-imagery transform; it is on the ladder because much of the
published literature applies it and still calls the result zero-calibration.

```bash
# Plan the ladder without running it
python -m experiments.launch_formal_gate --scope ladder --dry-run --seeds 0 1 2

# The reference-strength control that picks L0's preprocessing
python -m experiments.launch_formal_gate --scope reference --seeds 0
```

`protocol_id` encodes every dimension, but omits defaults, so a subject-level
unaligned run keeps a byte-identical ID to the pre-ladder evidence. Anything
else carries an explicit `-split-…` / `-align-euclidean` suffix, and the release
gate re-derives all four dimensions before accepting a log.

### Training budget

`--epochs` alone cannot buy more training: the stock `StepLR(15, 0.5)` has
already halved the rate three times by epoch 50. Use `--lr_schedule cosine`
(with `--patience`) to anneal across the whole declared budget. Measured on 2a,
raising the budget this way does *not* help — 50/step reaches 0.4722 while
500/cosine reaches 0.4439 — which is why the reference control exists.

## Official BCI Competition IV 2a source

`BNCI2014_001` normally uses MOABB. To reproduce against the original BCI
Competition IV 2a release instead, explicitly provide both official archives
under one local directory:

```
.cache/bciciv_2a/
  BCICIV_2a_gdf.zip
  true_labels.zip
```

Run a smoke test with a partial subject set only; such a log is intentionally
not eligible for paper aggregation:

```bash
python experiments/paper_runner.py \
    --variant eegnet --weighting equal --dataset BNCI2014_001 \
    --data-source official-gdf --official-gdf-root .cache/bciciv_2a \
    --seed 0 --epochs 1 --max_subjects 2 --log_dir .scratch/official_gdf_smoke
```

The loader accepts only the official 25-channel layout, explicitly retains its
22 EEG signals, and excludes `EOG-left`, `EOG-central`, and `EOG-right` even
when an MNE version labels all 25 signals as EEG. Each run log records both
archive SHA-256 values and this channel-selection contract.

## Experiment blocks → paper claims

| Block | Claim | Runs | What it proves |
|---|---|---|---|
| **A** | C1 | 4 variants × 3 seeds × 2 datasets = 24 | Difficulty-structured MTL > single / recon-aux / metric-aux |
| **B** | C2 | 5 weighting × 3 seeds × 1 dataset = 15 | Kendall uncertainty weighting is competitive / best |
| **C** | C3 | 3 attention × 3 seeds × 1 dataset = 9 | Per-head channel attention > global / none |
| **D** | — | 2 TF configs × 3 seeds × 1 dataset = 6 | Transformer refinement contribution |
| **E** | C4 (partial) | 3 datasets × 3 seeds = 9 | Cross-dataset generalization of flagship |
| Intrinsic-dim | C5 | 2 variants × 1 seed = 2 + probe | MTL reduces intrinsic dim |

Total: **≈65 full LOSO runs** ≈ 60–80 GPU-hours on 1× A100 at 50 epochs × 9 subjects. On 4× A100 in parallel: ~1 day wall time.

## Output structure

```
logs/
  difficulty-mtl_kendall_BNCI2014_001_s0.json   # one file per run
  single_equal_BNCI2014_001_s0.json
  ...
results/
  block_A_aux_comparison.csv
  block_B_weighting.csv
  block_C_attention.csv
  block_D_transformer.csv
  block_E_cross_dataset.csv
  params.csv
  paper_summary.md        # human-readable summary of all claims
```

Each per-run JSON contains `mean_accuracy`, `std_accuracy`, `per_subject`, `n_params`, and run config metadata — enough to reproduce tables and build the Pareto plot.

## Extending

- New weighting scheme: add a class in `mtl_weighting.py` and register it in `build_criterion`.
- New auxiliary: add a model class in `aux_baselines.py` and register it in `build_aux_model` and `paper_runner.build_experiment_model`.
- Add LaBraM / EEGPT comparison: place their forward pass behind `--variant labram-linear-probe` / `--variant eegpt-linear-probe`; the runner will drop in any model exposing `.forward(x) -> {'main': logits}`.

## Reproducibility

- Global seeds via `--seed`, applied to Python/NumPy/PyTorch, with cuDNN deterministic mode.
- MOABB dataset loading is deterministic given fixed subject IDs.
- `--data-source official-gdf` is opt-in and records archive content hashes,
  preprocessing choices, and the explicit 22-EEG/3-EOG channel contract.
- The `use_class_weights` config is `True` by default to handle LOSO class imbalance.
- Each run's JSON includes all non-default arguments — no hidden state.
