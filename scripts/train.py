#!/usr/bin/env python3
"""
Train a clinical sequence model for disease progression prediction.

Usage:
    python scripts/train.py --config configs/base.yaml \\
        [--override configs/transformer_large.yaml] \\
        --data-dir data/processed \\
        --output-dir checkpoints \\
        [--experiment-name my_exp]
"""

import argparse
import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader

from src.data.collate import clinical_collate_fn
from src.data.dataset import ClinicalSequenceDataset
from src.losses.multitask import MultiTaskLoss
from src.models.model_factory import build_model, count_parameters
from src.training.callbacks import EarlyStopping, MetricsLogger, ModelCheckpoint
from src.training.scheduler import get_scheduler
from src.training.trainer import ClinicalTrainer
from src.utils.helpers import get_device, load_config, set_seed


def main():
    parser = argparse.ArgumentParser(description="Train disease progression model")
    parser.add_argument("--config", required=True, help="Path to base config YAML")
    parser.add_argument("--override", default=None, help="Optional override config YAML")
    parser.add_argument("--data-dir", default="data/processed", help="Processed data directory")
    parser.add_argument("--output-dir", default="checkpoints", help="Checkpoint output directory")
    parser.add_argument("--experiment-name", default=None, help="MLflow experiment name")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config, args.override)
    set_seed(args.seed)

    train_cfg = config["training"]
    data_cfg = config["data"]

    # Device
    device = get_device()
    print(f"Using device: {device}")

    # Load preprocessed data
    print(f"Loading data from {args.data_dir}...")
    with open(os.path.join(args.data_dir, "train_sequences.pkl"), "rb") as f:
        train_seqs = pickle.load(f)
    with open(os.path.join(args.data_dir, "val_sequences.pkl"), "rb") as f:
        val_seqs = pickle.load(f)
    print(f"Loaded {len(train_seqs)} train / {len(val_seqs)} val sequences")

    max_seq_len = data_cfg.get("max_seq_len", 128)
    train_ds = ClinicalSequenceDataset(train_seqs, max_seq_len=max_seq_len)
    val_ds = ClinicalSequenceDataset(val_seqs, max_seq_len=max_seq_len)

    batch_size = train_cfg.get("batch_size", 32)
    n_workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=clinical_collate_fn, num_workers=n_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        collate_fn=clinical_collate_fn, num_workers=n_workers,
    )

    # Build model
    print("Building model...")
    model = build_model(config)
    params = count_parameters(model)
    print(f"Parameters: {params['total']:,} total ({params['trainable']:,} trainable)")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-5)),
    )

    # Scheduler
    scheduler = get_scheduler(
        optimizer,
        scheduler_type=train_cfg.get("scheduler_type", "warmup_cosine"),
        warmup_steps=int(train_cfg.get("warmup_steps", 200)),
        total_steps=int(train_cfg.get("total_steps", 5000)),
    )

    # Loss function
    loss_fn = MultiTaskLoss(
        task_weights=train_cfg.get("task_weights", {"survival": 1.0, "stage_6m": 0.5, "stage_12m": 0.5}),
        loss_type=train_cfg.get("loss_type", "cox"),
        use_uncertainty_weighting=bool(train_cfg.get("use_uncertainty_weighting", False)),
    )

    # Callbacks
    os.makedirs(args.output_dir, exist_ok=True)
    callbacks = [
        EarlyStopping(
            patience=int(train_cfg.get("early_stopping_patience", 10)),
            metric=f"val_{train_cfg.get('early_stopping_metric', 'c_index')}",
            mode="max",
        ),
        ModelCheckpoint(
            save_dir=args.output_dir,
            metric=f"val_{train_cfg.get('early_stopping_metric', 'c_index')}",
            mode="max",
            save_top_k=3,
        ),
        MetricsLogger(log_file=os.path.join(args.output_dir, "metrics.jsonl")),
    ]

    # MLflow setup
    mlflow_tracker = None
    if not args.no_mlflow:
        try:
            import mlflow
            mlflow_cfg = config.get("mlflow", {})
            exp_name = args.experiment_name or mlflow_cfg.get("experiment_name", "disease-progression")
            tracking_uri = mlflow_cfg.get("tracking_uri", "mlruns")
            from src.tracking.mlflow_tracker import setup_experiment, log_config
            setup_experiment(exp_name, tracking_uri)
            mlflow.start_run()
            log_config(config)
            mlflow.log_param("model_params_total", params["total"])
            mlflow_tracker = True
        except Exception as e:
            print(f"MLflow setup failed (continuing without tracking): {e}")

    # Train
    trainer = ClinicalTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        mlflow_tracker=mlflow_tracker,
        callbacks=callbacks,
        device=device,
    )

    try:
        best_metrics = trainer.fit(num_epochs=int(train_cfg.get("epochs", 50)))
        print("\nBest validation metrics:")
        for k, v in best_metrics.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
    finally:
        if mlflow_tracker:
            try:
                import mlflow
                mlflow.end_run()
            except Exception:
                pass


if __name__ == "__main__":
    main()
