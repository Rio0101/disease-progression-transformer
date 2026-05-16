"""
ONNX export utilities for ClinicalTransformer and ClinicalLSTM models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


class OnnxWrapper(nn.Module):
    """
    Wraps a clinical model so that it accepts positional tensor arguments
    instead of a dict batch — required for ONNX export.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        event_codes: Tensor,
        event_types: Tensor,
        event_times: Tensor,
        lab_values: Tensor,
        attention_mask: Tensor,
    ) -> tuple:
        batch = {
            "event_codes": event_codes,
            "event_types": event_types,
            "event_times": event_times,
            "lab_values": lab_values,
            "attention_mask": attention_mask,
        }
        output = self.model(batch)
        return output.survival_logits, output.stage_6m_logits, output.stage_12m_logits


def export_to_onnx(
    model: nn.Module,
    sample_batch: Dict[str, Tensor],
    output_path: str,
    opset_version: int = 17,
) -> str:
    """
    Export a clinical model to ONNX format with dynamic batch and sequence axes.

    Args:
        model:          Trained ClinicalTransformer or ClinicalLSTM.
        sample_batch:   A sample batch dict for tracing.
        output_path:    Path to write the .onnx file.
        opset_version:  ONNX opset version.

    Returns:
        Absolute path to the saved ONNX file.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    wrapper = OnnxWrapper(model)
    wrapper.eval()

    # Extract positional inputs from batch
    event_codes = sample_batch["event_codes"]
    event_types = sample_batch["event_types"]
    event_times = sample_batch["event_times"]
    lab_values = sample_batch["lab_values"]
    attention_mask = sample_batch["attention_mask"]

    dummy_inputs = (event_codes, event_types, event_times, lab_values, attention_mask)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_inputs,
            output_path,
            opset_version=opset_version,
            input_names=["event_codes", "event_types", "event_times", "lab_values", "attention_mask"],
            output_names=["survival_logits", "stage_6m_logits", "stage_12m_logits"],
            dynamic_axes={
                "event_codes":      {0: "batch_size", 1: "seq_len"},
                "event_types":      {0: "batch_size", 1: "seq_len"},
                "event_times":      {0: "batch_size", 1: "seq_len"},
                "lab_values":       {0: "batch_size", 1: "seq_len"},
                "attention_mask":   {0: "batch_size", 1: "seq_len"},
                "survival_logits":  {0: "batch_size"},
                "stage_6m_logits":  {0: "batch_size"},
                "stage_12m_logits": {0: "batch_size"},
            },
            do_constant_folding=True,
            verbose=False,
        )

    abs_path = str(Path(output_path).resolve())
    print(f"ONNX model exported to: {abs_path}")
    return abs_path


def verify_onnx_model(
    onnx_path: str,
    pytorch_model: nn.Module,
    sample_batch: Dict[str, Tensor],
    tol: float = 1e-4,
) -> bool:
    """
    Verify that ONNX model outputs match PyTorch model outputs within tolerance.

    Args:
        onnx_path:      Path to the exported ONNX file.
        pytorch_model:  The original PyTorch model.
        sample_batch:   Sample batch dict.
        tol:            Absolute tolerance for comparison.

    Returns:
        True if all outputs match within tolerance.
    """
    import onnx
    import onnxruntime as ort

    # Validate ONNX model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    # PyTorch inference
    pytorch_model.eval()
    with torch.no_grad():
        output = pytorch_model(sample_batch)

    pt_surv = output.survival_logits.numpy()
    pt_s6 = output.stage_6m_logits.numpy()
    pt_s12 = output.stage_12m_logits.numpy()

    # ONNX Runtime inference
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    ort_inputs = {
        "event_codes":    sample_batch["event_codes"].numpy().astype(np.int64),
        "event_types":    sample_batch["event_types"].numpy().astype(np.int64),
        "event_times":    sample_batch["event_times"].numpy().astype(np.float32),
        "lab_values":     sample_batch["lab_values"].numpy().astype(np.float32),
        "attention_mask": sample_batch["attention_mask"].numpy().astype(np.int64),
    }
    ort_surv, ort_s6, ort_s12 = sess.run(None, ort_inputs)

    # Compare
    surv_ok = np.allclose(pt_surv, ort_surv, atol=tol)
    s6_ok = np.allclose(pt_s6, ort_s6, atol=tol)
    s12_ok = np.allclose(pt_s12, ort_s12, atol=tol)

    all_ok = surv_ok and s6_ok and s12_ok
    if all_ok:
        print("ONNX verification passed: all outputs match within tolerance.")
    else:
        print(f"ONNX verification FAILED:")
        if not surv_ok:
            print(f"  survival max diff: {np.abs(pt_surv - ort_surv).max():.6f}")
        if not s6_ok:
            print(f"  stage_6m max diff: {np.abs(pt_s6 - ort_s6).max():.6f}")
        if not s12_ok:
            print(f"  stage_12m max diff: {np.abs(pt_s12 - ort_s12).max():.6f}")

    return all_ok
