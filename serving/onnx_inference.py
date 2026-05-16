"""
ONNX Runtime inference engine for the disease-progression-transformer model.
"""

from __future__ import annotations

import time
from typing import Dict, List

import numpy as np


class ONNXInferenceEngine:
    """
    Wraps an ONNX Runtime InferenceSession for clinical model inference.

    Supports CPU and (if available) CUDA/TensorRT execution providers.

    Args:
        model_path: Path to the .onnx model file.
        device:     "cpu" or "cuda".
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        import onnxruntime as ort

        self.model_path = model_path

        if device == "cuda":
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=providers,
        )
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

    def _prepare_inputs(self, batch: dict) -> Dict[str, np.ndarray]:
        """Convert batch tensors/arrays to numpy for ORT inference."""
        import torch

        inputs = {}
        for name in self.input_names:
            val = batch[name]
            if isinstance(val, torch.Tensor):
                val = val.cpu().numpy()
            val = np.asarray(val)
            # Cast to expected dtypes
            if name in ("event_codes", "event_types", "attention_mask"):
                val = val.astype(np.int64)
            else:
                val = val.astype(np.float32)
            inputs[name] = val
        return inputs

    def predict(self, batch: dict) -> Dict[str, np.ndarray]:
        """
        Run inference on a batch.

        Args:
            batch: Dict with keys event_codes, event_types, event_times,
                   lab_values, attention_mask.

        Returns:
            Dict with keys survival_logits, stage_6m_logits, stage_12m_logits.
        """
        ort_inputs = self._prepare_inputs(batch)
        outputs = self.session.run(self.output_names, ort_inputs)
        return {name: out for name, out in zip(self.output_names, outputs)}

    def benchmark(self, batch: dict, n_runs: int = 100) -> Dict[str, float]:
        """
        Measure inference latency and throughput.

        Args:
            batch:  Sample batch to run repeatedly.
            n_runs: Number of inference calls to time.

        Returns:
            Dict with keys:
              mean_latency_ms:  Mean per-batch latency in milliseconds.
              p95_latency_ms:   95th percentile latency.
              throughput_sps:   Samples per second.
        """
        ort_inputs = self._prepare_inputs(batch)
        batch_size = list(ort_inputs.values())[0].shape[0]

        latencies = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            self.session.run(self.output_names, ort_inputs)
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000.0)  # ms

        latencies = np.array(latencies)
        mean_lat = float(np.mean(latencies))
        p95_lat = float(np.percentile(latencies, 95))
        throughput = batch_size / (mean_lat / 1000.0)

        return {
            "mean_latency_ms": mean_lat,
            "p95_latency_ms": p95_lat,
            "throughput_sps": throughput,
        }


if __name__ == "__main__":
    # Simple smoke test / demo server using FastAPI
    import argparse

    parser = argparse.ArgumentParser(description="ONNX Inference Server")
    parser.add_argument("--model", required=True, help="Path to .onnx model file")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    try:
        from fastapi import FastAPI
        import uvicorn

        engine = ONNXInferenceEngine(args.model)
        app = FastAPI(title="Disease Progression Model")

        @app.get("/health")
        def health():
            return {"status": "ok", "model": args.model}

        @app.post("/predict")
        def predict(payload: dict):
            result = engine.predict(payload)
            return {k: v.tolist() for k, v in result.items()}

        print(f"Starting inference server on {args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)

    except ImportError:
        print("FastAPI/uvicorn not installed. Install with: pip install fastapi uvicorn")
