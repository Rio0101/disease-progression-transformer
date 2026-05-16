#!/usr/bin/env python3
"""
Export a trained PyTorch model to ONNX format.

Usage:
    python scripts/export_model.py \\
        --checkpoint checkpoints/best.pt \\
        --config configs/base.yaml \\
        --output models/model.onnx
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--output", default="models/model.onnx", help="Output ONNX path")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--verify", action="store_true", help="Verify ONNX output against PyTorch")
    args = parser.parse_args()

    from src.models.model_factory import build_model
    from src.utils.helpers import get_device, load_checkpoint, load_config
    from serving.onnx_export import export_to_onnx, verify_onnx_model

    config = load_config(args.config)
    device = torch.device("cpu")  # ONNX export on CPU

    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = build_model(config)
    load_checkpoint(args.checkpoint, model)
    model.eval()

    # Create a sample batch for tracing
    max_seq_len = config["data"].get("max_seq_len", 128)
    B, L = 2, max_seq_len
    sample_batch = {
        "event_codes": torch.randint(1, config["model"]["vocab_size"], (B, L)),
        "event_types": torch.randint(0, 4, (B, L)),
        "event_times": torch.rand(B, L) * 730,
        "lab_values": torch.randn(B, L),
        "attention_mask": torch.ones(B, L, dtype=torch.long),
    }

    # Export
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    onnx_path = export_to_onnx(model, sample_batch, args.output, opset_version=args.opset)

    # Verify
    if args.verify:
        print("\nVerifying ONNX model...")
        ok = verify_onnx_model(onnx_path, model, sample_batch)
        if not ok:
            sys.exit(1)

    print(f"\nExport complete: {onnx_path}")


if __name__ == "__main__":
    main()
