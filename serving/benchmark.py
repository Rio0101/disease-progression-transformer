"""
Latency and throughput benchmarking for PyTorch and ONNX inference.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


def run_benchmark(
    model_or_engine,
    test_loader: DataLoader,
    n_batches: int = 50,
    mode: str = "pytorch",
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    Measure per-batch and per-sample latency for a model or ONNX engine.

    Args:
        model_or_engine: PyTorch nn.Module or ONNXInferenceEngine.
        test_loader:     DataLoader for test data.
        n_batches:       Number of batches to time (will stop early if loader is shorter).
        mode:            "pytorch" or "onnx".
        device:          Device to run PyTorch inference on (ignored for ONNX).

    Returns:
        DataFrame with columns:
          batch_idx, batch_size, latency_ms, per_sample_ms
    """
    if device is None:
        device = torch.device("cpu")

    records = []

    if mode == "pytorch":
        model_or_engine.eval()
        model_or_engine.to(device)

    pbar = tqdm(test_loader, total=min(n_batches, len(test_loader)), desc=f"Benchmarking ({mode})")

    for batch_idx, batch in enumerate(pbar):
        if batch_idx >= n_batches:
            break

        # Determine batch size
        batch_size = batch["event_codes"].shape[0]

        if mode == "pytorch":
            # Move to device
            batch_device = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model_or_engine(batch_device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

        elif mode == "onnx":
            t0 = time.perf_counter()
            _ = model_or_engine.predict(batch)
            t1 = time.perf_counter()
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        latency_ms = (t1 - t0) * 1000.0
        records.append({
            "batch_idx": batch_idx,
            "batch_size": batch_size,
            "latency_ms": latency_ms,
            "per_sample_ms": latency_ms / batch_size,
        })

    df = pd.DataFrame(records)

    if len(df) > 0:
        print(f"\n{'='*50}")
        print(f"Benchmark Results ({mode})")
        print(f"{'='*50}")
        print(f"Batches timed:       {len(df)}")
        print(f"Mean latency:        {df['latency_ms'].mean():.2f} ms")
        print(f"P50 latency:         {df['latency_ms'].median():.2f} ms")
        print(f"P95 latency:         {df['latency_ms'].quantile(0.95):.2f} ms")
        print(f"Per-sample latency:  {df['per_sample_ms'].mean():.2f} ms")
        total_samples = df["batch_size"].sum()
        total_time_s = df["latency_ms"].sum() / 1000.0
        print(f"Throughput:          {total_samples / total_time_s:.1f} samples/s")
        print(f"{'='*50}\n")

    return df


def compare_pytorch_vs_onnx(
    pytorch_model,
    onnx_path: str,
    test_loader: DataLoader,
    n_batches: int = 50,
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    Side-by-side latency comparison between PyTorch and ONNX Runtime.

    Args:
        pytorch_model: Trained PyTorch model (nn.Module).
        onnx_path:     Path to the exported ONNX model file.
        test_loader:   DataLoader for test data.
        n_batches:     Number of batches to compare.
        device:        Device for PyTorch inference.

    Returns:
        Summary DataFrame comparing the two backends.
    """
    from serving.onnx_inference import ONNXInferenceEngine

    if device is None:
        device = torch.device("cpu")

    # Load ONNX engine
    onnx_engine = ONNXInferenceEngine(onnx_path, device="cpu")

    # Run both benchmarks
    print("Running PyTorch benchmark...")
    pt_df = run_benchmark(pytorch_model, test_loader, n_batches=n_batches,
                          mode="pytorch", device=device)

    print("Running ONNX benchmark...")
    onnx_df = run_benchmark(onnx_engine, test_loader, n_batches=n_batches,
                            mode="onnx")

    # Build comparison summary
    summary = pd.DataFrame({
        "Backend": ["PyTorch", "ONNX Runtime"],
        "Mean Latency (ms)": [
            pt_df["latency_ms"].mean() if len(pt_df) > 0 else float("nan"),
            onnx_df["latency_ms"].mean() if len(onnx_df) > 0 else float("nan"),
        ],
        "P95 Latency (ms)": [
            pt_df["latency_ms"].quantile(0.95) if len(pt_df) > 0 else float("nan"),
            onnx_df["latency_ms"].quantile(0.95) if len(onnx_df) > 0 else float("nan"),
        ],
        "Per-Sample Latency (ms)": [
            pt_df["per_sample_ms"].mean() if len(pt_df) > 0 else float("nan"),
            onnx_df["per_sample_ms"].mean() if len(onnx_df) > 0 else float("nan"),
        ],
    })

    print("\n" + "="*60)
    print("PyTorch vs ONNX Runtime Comparison")
    print("="*60)
    print(summary.to_string(index=False))
    if len(pt_df) > 0 and len(onnx_df) > 0:
        speedup = pt_df["latency_ms"].mean() / onnx_df["latency_ms"].mean()
        print(f"\nONNX speedup: {speedup:.2f}x")
    print("="*60)

    return summary


if __name__ == "__main__":
    import argparse
    import sys
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    parser = argparse.ArgumentParser(description="Benchmark disease progression model")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--onnx", help="Optional path to ONNX model for comparison")
    parser.add_argument("--n-batches", type=int, default=50)
    args = parser.parse_args()

    from src.utils.helpers import load_config, load_checkpoint, get_device
    from src.models.model_factory import build_model
    from src.data.preprocessing import Vocabulary, LabNormalizer
    from src.data.dataset import ClinicalSequenceDataset
    from src.data.collate import clinical_collate_fn
    import pickle

    config = load_config(args.config)
    device = get_device()

    model = build_model(config)
    load_checkpoint(args.checkpoint, model)
    model.eval()

    # Load test data
    with open(os.path.join(args.data_dir, "test_sequences.pkl"), "rb") as f:
        test_seqs = pickle.load(f)

    test_ds = ClinicalSequenceDataset(test_seqs, max_seq_len=config["data"]["max_seq_len"])
    test_loader = DataLoader(test_ds, batch_size=32, collate_fn=clinical_collate_fn,
                             num_workers=0)

    if args.onnx:
        compare_pytorch_vs_onnx(model, args.onnx, test_loader, n_batches=args.n_batches,
                                 device=device)
    else:
        run_benchmark(model, test_loader, n_batches=args.n_batches,
                      mode="pytorch", device=device)
