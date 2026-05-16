"""Tests for ONNX export and inference (skipped if onnxruntime not installed)."""

import pytest
import torch

ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")


def test_onnx_export(small_transformer, sample_batch, tmp_path):
    """Model should export to ONNX without errors."""
    from serving.onnx_export import export_to_onnx

    small_transformer.eval()
    onnx_path = str(tmp_path / "model.onnx")
    result_path = export_to_onnx(small_transformer, sample_batch, onnx_path, opset_version=17)

    import os
    assert os.path.exists(result_path)
    assert result_path.endswith(".onnx")

    # Validate the ONNX model
    model = onnx.load(result_path)
    onnx.checker.check_model(model)


def test_onnx_output_matches_pytorch(small_transformer, sample_batch, tmp_path):
    """ONNX outputs should match PyTorch outputs within tolerance."""
    from serving.onnx_export import export_to_onnx, verify_onnx_model

    small_transformer.eval()
    onnx_path = str(tmp_path / "model_verify.onnx")
    export_to_onnx(small_transformer, sample_batch, onnx_path)

    ok = verify_onnx_model(onnx_path, small_transformer, sample_batch, tol=1e-4)
    assert ok, "ONNX outputs do not match PyTorch outputs within tolerance"


def test_onnx_inference_engine(tmp_path, small_transformer, sample_batch):
    """ONNXInferenceEngine should predict without errors."""
    from serving.onnx_export import export_to_onnx
    from serving.onnx_inference import ONNXInferenceEngine

    small_transformer.eval()
    onnx_path = str(tmp_path / "model_engine.onnx")
    export_to_onnx(small_transformer, sample_batch, onnx_path)

    engine = ONNXInferenceEngine(onnx_path, device="cpu")
    outputs = engine.predict(sample_batch)

    assert "survival_logits" in outputs
    assert "stage_6m_logits" in outputs
    assert "stage_12m_logits" in outputs

    B = sample_batch["event_codes"].shape[0]
    import numpy as np
    assert outputs["survival_logits"].shape == (B,)
    assert outputs["stage_6m_logits"].shape[0] == B


def test_onnx_benchmark(tmp_path, small_transformer, sample_batch):
    """ONNXInferenceEngine benchmark should return expected keys."""
    from serving.onnx_export import export_to_onnx
    from serving.onnx_inference import ONNXInferenceEngine

    small_transformer.eval()
    onnx_path = str(tmp_path / "model_bench.onnx")
    export_to_onnx(small_transformer, sample_batch, onnx_path)

    engine = ONNXInferenceEngine(onnx_path, device="cpu")
    results = engine.benchmark(sample_batch, n_runs=5)

    assert "mean_latency_ms" in results
    assert "p95_latency_ms" in results
    assert "throughput_sps" in results
    assert results["mean_latency_ms"] > 0
    assert results["throughput_sps"] > 0
