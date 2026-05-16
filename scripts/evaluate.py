#!/usr/bin/env python3
"""
Evaluate a trained model on the test set.

Usage:
    python scripts/evaluate.py \\
        --checkpoint checkpoints/best.pt \\
        --config configs/base.yaml \\
        --data-dir data/processed \\
        --output-dir reports/
"""

import argparse
import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.collate import clinical_collate_fn
from src.data.dataset import ClinicalSequenceDataset
from src.evaluation.calibration import CalibrationAnalyzer
from src.evaluation.metrics import compute_all_metrics
from src.models.model_factory import build_model
from src.utils.helpers import get_device, load_checkpoint, load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate disease progression model")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    config = load_config(args.config)
    device = get_device()

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = build_model(config)
    load_checkpoint(args.checkpoint, model)
    model.eval().to(device)

    # Load test data
    with open(os.path.join(args.data_dir, "test_sequences.pkl"), "rb") as f:
        test_seqs = pickle.load(f)
    print(f"Evaluating on {len(test_seqs)} test sequences")

    max_seq_len = config["data"].get("max_seq_len", 128)
    test_ds = ClinicalSequenceDataset(test_seqs, max_seq_len=max_seq_len)
    test_loader = DataLoader(
        test_ds, batch_size=64, shuffle=False,
        collate_fn=clinical_collate_fn, num_workers=0,
    )

    # Collect predictions
    all_surv, all_s6, all_s12 = [], [], []
    all_tte, all_event, all_g6, all_g12 = [], [], [], []
    patient_ids = []

    with torch.no_grad():
        for batch in test_loader:
            batch_device = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            output = model(batch_device)
            all_surv.append(output.survival_logits.cpu().numpy())
            all_s6.append(output.stage_6m_logits.cpu().numpy())
            all_s12.append(output.stage_12m_logits.cpu().numpy())
            all_tte.append(batch["time_to_event"].numpy())
            all_event.append(batch["event_occurred"].numpy())
            all_g6.append(batch["stage_6m"].numpy())
            all_g12.append(batch["stage_12m"].numpy())
            patient_ids.extend(batch.get("patient_ids", []))

    predictions = {
        "survival": np.concatenate(all_surv),
        "stage_6m": np.concatenate(all_s6),
        "stage_12m": np.concatenate(all_s12),
    }
    targets = {
        "time_to_event": np.concatenate(all_tte),
        "event_occurred": np.concatenate(all_event),
        "stage_6m": np.concatenate(all_g6),
        "stage_12m": np.concatenate(all_g12),
    }

    eval_times = config.get("evaluation", {}).get("eval_times", [90, 180, 365, 730])
    metrics = compute_all_metrics(predictions, targets, eval_times=[float(t) for t in eval_times])

    # Print metrics table
    print("\n" + "="*50)
    print("Test Set Evaluation Results")
    print("="*50)
    for k, v in sorted(metrics.items()):
        if isinstance(v, float):
            print(f"  {k:<30s}: {v:.4f}")

    # Attention visualization for first 5 patients
    if hasattr(model, "transformer"):  # Only for transformer models
        print("\nGenerating attention heatmaps for 5 patients...")
        from src.visualization.attention import AttentionVisualizer
        viz = AttentionVisualizer()

        for i in range(min(5, len(test_seqs))):
            seq = test_seqs[i]
            pid = seq.patient_id
            sample_batch = test_ds[i]
            sample_batch = {k: v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else v
                           for k, v in sample_batch.items()}
            sample_batch["patient_ids"] = [pid]

            try:
                attn = viz.extract_attention_weights(model, sample_batch, layer=-1)
                attn_avg = viz.average_heads(attn)[0]  # (L, L) for patient 0
                L = min(seq.seq_len, 20)
                labels = [f"CLS"] + [f"E{j}" for j in range(L - 1)]
                out_path = os.path.join(args.output_dir, f"attention_{pid}.png")
                viz.plot_attention_heatmap(attn_avg[:L, :L], labels[:L], pid, out_path)
                print(f"  Saved: {out_path}")
            except Exception as e:
                print(f"  Skipping attention for {pid}: {e}")

    # Calibration plot
    print("\nGenerating calibration plot...")
    event_prob = torch.sigmoid(torch.tensor(predictions["survival"])).numpy()
    event_occurred = targets["event_occurred"]
    cal = CalibrationAnalyzer()
    cal_data = cal.reliability_diagram_data(event_occurred, event_prob,
                                            n_bins=config.get("evaluation", {}).get("n_calibration_bins", 10))
    ece = cal.compute_ece(event_occurred, event_prob)
    print(f"  ECE: {ece:.4f}")
    cal.plot_calibration(cal_data, os.path.join(args.output_dir, "calibration.png"),
                         model_name=config["model"].get("model_type", "model"))

    print(f"\nAll outputs saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
