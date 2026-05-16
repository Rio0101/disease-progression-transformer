"""
TorchServe handler for the ClinicalTransformer model.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import numpy as np
import torch

try:
    from ts.torch_handler.base_handler import BaseHandler
except ImportError:
    # Fallback for environments without torchserve installed
    class BaseHandler:
        def initialize(self, context): pass
        def preprocess(self, data): return data
        def inference(self, data): return data
        def postprocess(self, output): return output


class ClinicalModelHandler(BaseHandler):
    """
    TorchServe handler for the ClinicalTransformer disease progression model.

    Expected input JSON format:
    {
        "event_codes": [[3, 5, 10, ...]],       # (B, L) int lists
        "event_types": [[0, 2, 3, ...]],
        "event_times": [[0.0, 15.0, 43.0, ...]],
        "lab_values":  [[0.0, 0.0, -0.5, ...]],
        "attention_mask": [[1, 1, 1, ...]]
    }

    Output JSON format:
    {
        "survival_logits": [...],
        "stage_6m_logits": [[...]],
        "stage_12m_logits": [[...]]
    }
    """

    def __init__(self):
        super().__init__()
        self.model = None
        self.device = None
        self.initialized = False

    def initialize(self, context) -> None:
        """Load model from serialized file."""
        from src.models.transformer import ClinicalTransformer
        from src.utils.helpers import load_config

        self.manifest = context.manifest
        properties = context.system_properties
        model_dir = properties.get("model_dir")

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load config
        config_path = os.path.join(model_dir, "config.yaml")
        if os.path.exists(config_path):
            config = load_config(config_path)
            model_config = config.get("model", config)
        else:
            # Fallback to default config
            model_config = {
                "vocab_size": 94, "num_event_types": 4, "d_model": 128,
                "n_heads": 8, "n_layers": 4, "dim_feedforward": 512,
                "dropout": 0.0, "max_seq_len": 128,
                "temporal_encoding_type": "sinusoidal",
                "pooling_type": "cls", "num_stage_classes": 4,
                "num_lab_codes": 10, "survival_head_type": "cox",
            }

        self.model = ClinicalTransformer(model_config)

        # Load weights
        serialized_file = self.manifest["model"]["serializedFile"]
        model_pt_path = os.path.join(model_dir, serialized_file)
        if os.path.exists(model_pt_path):
            state = torch.load(model_pt_path, map_location=self.device)
            if "model_state_dict" in state:
                self.model.load_state_dict(state["model_state_dict"])
            else:
                self.model.load_state_dict(state)

        self.model.to(self.device)
        self.model.eval()
        self.initialized = True

    def preprocess(self, data: List[Any]) -> Dict[str, torch.Tensor]:
        """Parse JSON input into batch tensors."""
        # data is a list of request bodies
        payload = data[0] if isinstance(data, list) else data
        if isinstance(payload, (bytes, bytearray)):
            payload = json.loads(payload.decode("utf-8"))
        if isinstance(payload, dict) and "body" in payload:
            payload = payload["body"]
        if isinstance(payload, (bytes, bytearray)):
            payload = json.loads(payload.decode("utf-8"))

        batch = {
            "event_codes": torch.tensor(payload["event_codes"], dtype=torch.long),
            "event_types": torch.tensor(payload["event_types"], dtype=torch.long),
            "event_times": torch.tensor(payload["event_times"], dtype=torch.float),
            "lab_values": torch.tensor(payload["lab_values"], dtype=torch.float),
            "attention_mask": torch.tensor(payload["attention_mask"], dtype=torch.long),
        }
        return {k: v.to(self.device) for k, v in batch.items()}

    def inference(self, data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Run model forward pass."""
        with torch.no_grad():
            output = self.model(data)
        return output

    def postprocess(self, output) -> List[Dict]:
        """Convert model output to JSON-serializable format."""
        return [{
            "survival_logits": output.survival_logits.cpu().tolist(),
            "stage_6m_logits": output.stage_6m_logits.cpu().tolist(),
            "stage_12m_logits": output.stage_12m_logits.cpu().tolist(),
        }]
