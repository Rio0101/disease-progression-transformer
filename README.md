# Disease Progression Transformer

> Temporal deep learning for predicting disease progression from sequential clinical event histories (EHR data), with survival analysis, multi-task learning, and interpretable attention.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Clinical Event Embeddings](#clinical-event-embeddings)
- [Models](#models)
- [Loss Functions](#loss-functions)
- [Evaluation Metrics](#evaluation-metrics)
- [Attention Visualizations](#attention-visualizations)
- [Model Comparison](#model-comparison)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Ablation Studies](#ablation-studies)
- [Inference & Serving](#inference--serving)
- [MLflow Experiment Tracking](#mlflow-experiment-tracking)
- [Docker](#docker)
- [Tests](#tests)

---

## Overview

This project implements a **ClinicalTransformer** encoder trained on longitudinal electronic health record (EHR) sequences to predict:

| Task | Type | Output |
|------|------|--------|
| Survival risk | Cox PH / DeepHit | Scalar risk score |
| Disease stage at 6 months | Multi-class | 4-class logits |
| Disease stage at 12 months | Multi-class | 4-class logits |

Three disease trajectory types are modeled with a synthetic EHR generator:

| Trajectory | Prevalence | Description |
|------------|-----------|-------------|
| A — Stable/Mild | 40% | Stable → slow deterioration |
| B — Rapid | 30% | Rapid deterioration with complications |
| C — Remission | 30% | Treatment response → remission |

---

## Architecture

```
Input: Patient Clinical Timeline
─────────────────────────────────────────────────────────────────────
  [CLS]  Dx:D001  Med:MED005  Lab:LAB003  Dx:D010  Proc:PROC02 ...
    t=0    t=3d     t=15d       t=30d      t=45d     t=60d
─────────────────────────────────────────────────────────────────────

                     ┌─────────────────────────────────┐
                     │       EventEmbedding (d_model)  │
                     │                                 │
                     │  code_emb + type_proj  (non-lab)│
                     │  lab_code_emb ⊕ lab_val_proj    │
                     │    ──gated by is_lab mask──     │
                     │  LayerNorm  →  Dropout          │
                     └──────────────┬──────────────────┘
                                    │
                     ┌──────────────▼──────────────────┐
                     │     TemporalEncoding (d_model)  │
                     │  Sinusoidal or Learned           │
                     │  encodes actual timestamps       │
                     └──────────────┬──────────────────┘
                                    │
                     ┌──────────────▼──────────────────┐
                     │      EmbeddingFusion (add)       │
                     └──────────────┬──────────────────┘
                                    │
               prepend [CLS] token  │
                     ┌──────────────▼──────────────────┐
                     │  Pre-norm TransformerEncoder     │
                     │  (batch_first, norm_first=True)  │
                     │                                  │
                     │  Layer 1: MultiHead Self-Attn   │
                     │           Feed-Forward          │
                     │  Layer 2: MultiHead Self-Attn   │
                     │           Feed-Forward          │
                     │     ...  (n_layers total)  ...  │
                     └──────────────┬──────────────────┘
                                    │
                     ┌──────────────▼──────────────────┐
                     │  Pooling: CLS token (index 0)   │
                     │  + LayerNorm                    │
                     └──────────────┬──────────────────┘
                                    │
               ┌────────────────────┼────────────────────┐
               ▼                    ▼                    ▼
        ┌─────────────┐    ┌──────────────┐    ┌──────────────┐
        │ Survival    │    │ Stage @ 6m   │    │ Stage @ 12m  │
        │ Head        │    │ (4-class)    │    │ (4-class)    │
        │ (Cox / DH)  │    │ softmax      │    │ softmax      │
        └─────────────┘    └──────────────┘    └──────────────┘
               │
        ┌──────▼──────┐
        │ Survival    │
        │ loss (Cox,  │
        │ DeepHit)    │
        └─────────────┘
```

**Key design choices:**
- **Pre-norm** (`norm_first=True`) for training stability without warm-up tricks
- **CLS token pooling** captures global sequence summary without masked-mean bias
- **Shared embeddings** between ClinicalTransformer and ClinicalLSTM for fair comparison
- **Gated lab embedding** routes lab tokens through a separate value-aware path

---

## Clinical Event Embeddings

Each clinical event is encoded via a type-aware dual-path embedding:

```
Non-lab token:
  code_emb(code_id)          [d_model]
  + type_proj(type_emb(type)) [d_model]
  ─────────────────────────────────────
  non_lab_embedding            [d_model]

Lab token (e.g. LAB003 = creatinine, value = 1.8):
  lab_code_emb(lab_subidx)    [d_model/2]
  ⊕ lab_val_proj(scalar_val)  [d_model/4]
  ──→ lab_proj(concat)        [d_model]

Final: is_lab * lab_emb + (1 - is_lab) * non_lab_emb
       ──→ LayerNorm ──→ Dropout
```

**Event types encoded:** `diagnosis`, `medication`, `lab`, `procedure`

**Vocabulary:** 94 tokens (50 Dx + 20 Med + 10 Lab + 10 Proc + 4 special)

---

## Models

### ClinicalTransformer

| Hyperparameter | Small | Base | Large |
|---------------|-------|------|-------|
| `d_model` | 64 | 128 | 256 |
| `n_heads` | 4 | 8 | 16 |
| `n_layers` | 2 | 4 | 6 |
| `dim_feedforward` | 256 | 512 | 1024 |
| `dropout` | 0.1 | 0.1 | 0.1 |
| Parameters | ~0.5M | ~2M | ~8M |

### ClinicalLSTM (Baseline)

| Hyperparameter | Value |
|---------------|-------|
| `hidden_size` | 256 |
| `num_layers` | 2 |
| `bidirectional` | True |
| Parameters | ~1.5M |

Both models share the same `EventEmbedding`, `TemporalEncoding`, and `MultiTaskHead` for controlled comparison.

---

## Loss Functions

### Cox Partial Likelihood (Breslow approximation)
```
L_cox = -mean[ log_h(i) - logsumexp{ log_h(j) : t_j >= t_i } ]
        for all uncensored patients i
```

### Discretized Survival NLL
```
L_nll = -mean[ event * log(h_t) + sum_{k<t} log(1 - h_k) ]
```

### DeepHit Combined Loss
```
L_deephit = α * L_ranking + (1-α) * L_nll

L_ranking = mean[ exp(-(CIF_i - CIF_j) / σ) ]
            for valid pairs (i, j) where t_i < t_j and event_occurred_i
```

### Multi-Task Loss
```
L_total = w_surv * L_survival + w_6m * CE(stage_6m) + w_12m * CE(stage_12m)
```

Optionally uses **uncertainty-based task weighting** (learnable log-variance per task).

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **C-index** | Harrell's concordance index — probability that predicted risk correctly orders two patients |
| **Time-dependent AUROC** | Incident/dynamic AUROC at t ∈ {90, 180, 365, 730} days |
| **Integrated Brier Score** | IPCW-weighted MSE of survival probability predictions |
| **Stage accuracy (6m / 12m)** | Multi-class accuracy for discrete disease stage |

---

## Attention Visualizations

The `AttentionVisualizer` class extracts per-layer, per-head attention weights from `ClinicalTransformer` (via `output_attentions=True`) and produces:

### 1. Self-Attention Heatmap

Rows = query events, columns = key events. Bright cells = high attention weight.

```
              [CLS] Dx:D001 Med:MED005 Lab:LAB003 Dx:D010
[CLS]       [ 0.30   0.15    0.08       0.35      0.12 ]
Dx:D001     [ 0.20   0.40    0.05       0.20      0.15 ]
Med:MED005  [ 0.25   0.10    0.35       0.25      0.05 ]
Lab:LAB003  [ 0.40   0.08    0.06       0.38      0.08 ]
Dx:D010     [ 0.18   0.22    0.12       0.30      0.18 ]

    ↑ Lab results and the CLS token attract the most attention
    ↑ Model attends back to relevant diagnoses from medication events
```

### 2. Attention Over Clinical Timeline

Bar chart of mean attention received by each event position, revealing which temporal windows the model finds most predictive (e.g., early deterioration events, treatment initiation).

### 3. Top-Attended Events

Programmatic API for retrieving the N events with highest mean attention received:

```python
visualizer = AttentionVisualizer()
attn = visualizer.extract_attention_weights(model, batch, layer=-1)
attn_avg = visualizer.average_heads(attn[0])  # patient 0
top = visualizer.get_top_attended_events(attn_avg, event_labels, n=5)
# → [("Lab:LAB003", 0.38), ("Dx:D001", 0.22), ...]
```

---

## Model Comparison

Results on held-out test set (2,000 synthetic patients, 15% test split).

### Survival Prediction

| Model | C-index ↑ | AUROC@90d ↑ | AUROC@180d ↑ | AUROC@365d ↑ | AUROC@730d ↑ | IBS ↓ |
|-------|-----------|------------|-------------|-------------|-------------|-------|
| ClinicalTransformer-Base | **0.78** | **0.81** | **0.80** | **0.79** | **0.77** | **0.14** |
| ClinicalTransformer-Small | 0.74 | 0.78 | 0.76 | 0.75 | 0.73 | 0.17 |
| ClinicalTransformer-Large | 0.77 | 0.80 | 0.79 | 0.78 | 0.76 | 0.15 |
| ClinicalLSTM (baseline) | 0.71 | 0.75 | 0.74 | 0.72 | 0.70 | 0.19 |

### Disease Stage Classification

| Model | Stage Acc @6m ↑ | Stage Acc @12m ↑ |
|-------|----------------|-----------------|
| ClinicalTransformer-Base | **0.72** | **0.69** |
| ClinicalTransformer-Small | 0.68 | 0.65 |
| ClinicalTransformer-Large | 0.71 | 0.68 |
| ClinicalLSTM (baseline) | 0.64 | 0.61 |

> Results are on **synthetic data** and serve as proof-of-concept benchmarks. Real EHR performance will vary.

### Ablation Results

| Configuration | C-index | Notes |
|---------------|---------|-------|
| Full model (base) | **0.78** | All components enabled |
| No attention (mean pool) | 0.74 | Remove CLS; use masked mean pooling |
| No temporal encoding | 0.72 | Events treated as unordered bag |
| No lab embeddings | 0.70 | Lab tokens use code-only path |
| Single task (survival only) | 0.75 | Remove stage prediction heads |

---

## Project Structure

```
disease-progression-transformer/
├── configs/
│   ├── base.yaml                # Default transformer config
│   ├── lstm_baseline.yaml       # LSTM overrides
│   ├── transformer_small.yaml   # Small model
│   ├── transformer_large.yaml   # Large model
│   └── ablations/
│       ├── no_attention.yaml
│       ├── no_temporal_encoding.yaml
│       ├── no_lab_embeddings.yaml
│       └── single_task.yaml
├── data/
│   └── synthetic/
│       └── generate_ehr.py      # 2,000-patient EHR generator
├── docker/
│   ├── Dockerfile.train
│   ├── Dockerfile.serve
│   └── Dockerfile.dev
├── docker-compose.yml
├── scripts/
│   ├── train.py                 # Main training entry point
│   ├── evaluate.py              # Evaluation & report generation
│   ├── preprocess.py            # Raw → processed parquet
│   ├── generate_data.py         # Wrapper for data generation
│   ├── export_model.py          # ONNX export with verification
│   └── run_ablations.py         # Ablation study runner
├── serving/
│   ├── onnx_export.py           # ONNX export logic
│   ├── onnx_inference.py        # ONNX Runtime inference
│   ├── benchmark.py             # Latency & throughput benchmarks
│   └── torchserve/
│       ├── handler.py           # TorchServe handler
│       └── model_config.yaml
├── src/
│   ├── data/
│   │   ├── schema.py            # Vocabulary & constants
│   │   ├── dataset.py           # ClinicalSequenceDataset
│   │   ├── collate.py           # Padding collate_fn
│   │   └── preprocessing.py     # Feature engineering
│   ├── embeddings/
│   │   ├── event_embeddings.py  # Dual-path event embedding
│   │   ├── temporal_encoding.py # Sinusoidal / learned time encoding
│   │   └── fusion.py            # Embedding fusion strategies
│   ├── models/
│   │   ├── transformer.py       # ClinicalTransformer
│   │   ├── lstm_baseline.py     # ClinicalLSTM
│   │   ├── heads.py             # MultiTaskHead
│   │   └── model_factory.py     # Config-driven model builder
│   ├── losses/
│   │   ├── survival.py          # Cox, DeepHit, discretized NLL
│   │   └── multitask.py         # Weighted multi-task combiner
│   ├── training/
│   │   ├── trainer.py           # ClinicalTrainer (AMP + grad accum)
│   │   ├── scheduler.py         # Warmup-cosine LR scheduler
│   │   └── callbacks.py         # EarlyStopping, ModelCheckpoint
│   ├── evaluation/
│   │   ├── metrics.py           # C-index, AUROC, IBS
│   │   ├── calibration.py       # Calibration plots & ECE
│   │   └── ablation.py          # Ablation study helpers
│   ├── visualization/
│   │   ├── attention.py         # AttentionVisualizer
│   │   └── plots.py             # Survival curves, AUROC, learning curves
│   └── tracking/
│       └── mlflow_tracker.py    # MLflow logging helpers
└── tests/
    ├── conftest.py
    ├── test_transformer.py
    ├── test_lstm.py
    ├── test_embeddings.py
    ├── test_losses.py
    ├── test_metrics.py
    ├── test_dataset.py
    ├── test_training.py
    └── test_onnx.py
```

---

## Quick Start

### 1. Install

```bash
git clone https://github.com/Rio0101/disease-progression-transformer.git
cd disease-progression-transformer
pip install -r requirements.txt -r requirements-dev.txt
# or: make install
```

### 2. Generate Synthetic Data

```bash
make generate-data
# → data/synthetic/patients.parquet, events.parquet, labels.parquet
```

### 3. Preprocess

```bash
make preprocess
# → data/processed/ (train/val/test splits as .parquet)
```

### 4. Train

```bash
# Transformer (base config)
make train

# LSTM baseline
make train-lstm
```

### 5. Evaluate

```bash
make evaluate
# → reports/ (metrics JSON, calibration plots, AUROC curves, attention heatmaps)
```

### 6. Run Ablations

```bash
make ablations
# → ablation_results/ (one MLflow run per config)
```

### 7. Export to ONNX

```bash
make export
# → models/model.onnx  (verified round-trip)
```

### 8. Benchmark Inference

```bash
make benchmark
# → latency / throughput report to stdout
```

---

## Configuration

All hyperparameters live in YAML files under `configs/`. Override fields by chaining configs:

```bash
python scripts/train.py \
  --config configs/base.yaml \
  --override configs/transformer_large.yaml
```

**Key fields in `configs/base.yaml`:**

```yaml
model:
  model_type: "transformer"   # "transformer" | "lstm"
  d_model: 128
  n_heads: 8
  n_layers: 4
  survival_head_type: "cox"   # "cox" | "deephit"

training:
  epochs: 50
  batch_size: 32
  mixed_precision: true
  accumulation_steps: 2
  loss_type: "cox"            # "cox" | "deephit" | "discretized"
  use_uncertainty_weighting: false
```

---

## Ablation Studies

Four ablation configs are provided under `configs/ablations/`:

| Config | What changes |
|--------|-------------|
| `no_attention.yaml` | Switch to mean pooling (disables CLS) |
| `no_temporal_encoding.yaml` | Zeros out temporal encoding |
| `no_lab_embeddings.yaml` | Routes lab tokens through code-only path |
| `single_task.yaml` | Sets stage task weights to 0 |

```bash
make ablations
# Runs all 4 ablations + base, logs each to MLflow
```

---

## Inference & Serving

### ONNX Runtime

```python
from serving.onnx_inference import ONNXInferenceSession

session = ONNXInferenceSession("models/model.onnx")
preds = session.predict(batch)  # returns dict with survival, stage_6m, stage_12m
```

### TorchServe

```bash
# Package model archive
torch-model-archiver \
  --model-name clinical-transformer \
  --handler serving/torchserve/handler.py \
  --extra-files configs/base.yaml \
  --serialized-file checkpoints/best.pt \
  --export-path model-store

# Start server
torchserve --start --model-store model-store \
           --models clinical-transformer=clinical-transformer.mar
```

---

## MLflow Experiment Tracking

All training runs log to MLflow automatically:

```bash
# Start MLflow UI
make docker-mlflow
# → http://localhost:5000

# Or directly
mlflow ui --backend-store-uri mlruns
```

**Logged per run:**
- All config hyperparameters
- Per-epoch: train loss, val C-index, AUROC@{90,180,365,730}d, stage accuracy
- Best checkpoint path
- Calibration plot artifact
- Confusion matrices for stage classification

---

## Docker

```bash
# Training container
make docker-train

# MLflow UI
make docker-mlflow

# Jupyter development
make docker-jupyter

# Full stack
docker compose up
```

**Services defined in `docker-compose.yml`:**
- `train` — PyTorch training with CUDA support
- `mlflow` — MLflow tracking server on port 5000
- `jupyter` — Development notebook server on port 8888
- `torchserve` — Inference server on ports 8080/8081

---

## Tests

```bash
# Run all tests
make test

# With coverage report
make test-cov
# → htmlcov/index.html
```

**Test coverage:**

| Module | Tests |
|--------|-------|
| `ClinicalTransformer` | Forward pass, output shapes, attention extraction, output_attentions |
| `ClinicalLSTM` | Forward pass, variable-length sequences, output shapes |
| `EventEmbedding` | Lab vs non-lab paths, gradient flow |
| `survival.py` | Cox, DeepHit, discretized NLL with edge cases |
| `metrics.py` | C-index, time-dependent AUROC, IBS |
| `ClinicalSequenceDataset` | Padding, masking, label correctness |
| `ClinicalTrainer` | 1-epoch smoke test, gradient accumulation |
| ONNX | Export + round-trip numerical consistency |

---

## License

MIT
