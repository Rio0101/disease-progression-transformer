"""
Attention weight extraction and visualization for clinical transformer models.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


class AttentionVisualizer:
    """
    Tools for extracting and plotting transformer attention weights.

    Works with ClinicalTransformer by forwarding with output_attentions=True.
    """

    def extract_attention_weights(
        self,
        model,
        batch: dict,
        layer: int = -1,
    ) -> np.ndarray:
        """
        Extract attention weights from a specific transformer layer.

        Args:
            model: ClinicalTransformer instance.
            batch: Dict batch (on the same device as the model).
            layer: Which layer to extract (-1 = last layer).

        Returns:
            (B, H, L, L) numpy array of attention weights.
        """
        import torch

        model.eval()
        with torch.no_grad():
            output = model(batch, output_attentions=True)

        if output.attentions is None:
            raise ValueError("Model did not return attention weights. "
                             "Only ClinicalTransformer supports output_attentions=True.")

        # output.attentions is a tuple of (B, H, L, L) tensors per layer
        attn = output.attentions[layer]  # (B, H, L, L)
        return attn.cpu().numpy()

    def average_heads(self, attn: np.ndarray) -> np.ndarray:
        """
        Average attention weights over heads.

        Args:
            attn: (B, H, L, L) attention weights.

        Returns:
            (B, L, L) averaged attention.
        """
        return attn.mean(axis=1)

    def plot_attention_heatmap(
        self,
        attention: np.ndarray,
        event_labels: List[str],
        patient_id: str,
        output_path: str,
    ) -> None:
        """
        Plot a seaborn heatmap of attention weights for a single patient.

        Args:
            attention:    (L, L) attention matrix (query x key).
            event_labels: List of event label strings for axis ticks.
            patient_id:   Patient identifier for the plot title.
            output_path:  Path to save the figure.
        """
        import matplotlib.pyplot as plt
        import seaborn as sns

        L = len(event_labels)
        fig, ax = plt.subplots(figsize=(max(8, L * 0.4), max(6, L * 0.35)))

        # Truncate attention to match labels
        attn = attention[:L, :L]

        sns.heatmap(
            attn,
            xticklabels=event_labels,
            yticklabels=event_labels,
            cmap="viridis",
            ax=ax,
            cbar_kws={"label": "Attention Weight"},
            vmin=0.0,
            square=True,
        )
        ax.set_title(f"Self-Attention Heatmap — Patient {patient_id}")
        ax.set_xlabel("Key (event attended to)")
        ax.set_ylabel("Query (event attending)")

        if L > 20:
            ax.set_xticklabels(ax.get_xticklabels(), fontsize=6, rotation=90)
            ax.set_yticklabels(ax.get_yticklabels(), fontsize=6)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def plot_attention_over_time(
        self,
        attention: np.ndarray,
        event_times: List[float],
        output_path: str,
    ) -> None:
        """
        Plot average attention received by each token over time.

        This shows which time points in the clinical timeline the model
        attends to most when making predictions (CLS → all positions).

        Args:
            attention:    (L, L) attention matrix.
            event_times:  List of event times in days corresponding to each position.
            output_path:  Path to save the figure.
        """
        import matplotlib.pyplot as plt

        # Average attention from all queries to each key (column mean)
        # Then plot against event time
        attn_received = attention.mean(axis=0)  # (L,)
        L = min(len(attn_received), len(event_times))

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(range(L), attn_received[:L], alpha=0.7, color="steelblue")
        ax.set_xlabel("Event Position (time order)")
        ax.set_ylabel("Mean Attention Received")
        ax.set_title("Attention Weight Over Clinical Timeline")

        # Add time labels on x-axis
        step = max(1, L // 20)
        ax.set_xticks(range(0, L, step))
        ax.set_xticklabels(
            [f"{event_times[i]:.0f}d" for i in range(0, L, step)],
            rotation=45, fontsize=8,
        )

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def get_top_attended_events(
        self,
        attention: np.ndarray,
        event_labels: List[str],
        n: int = 5,
    ) -> List[Tuple[str, float]]:
        """
        Return the top-n most attended-to events (by column mean attention).

        Args:
            attention:    (L, L) attention matrix.
            event_labels: Event label strings.
            n:            Number of top events to return.

        Returns:
            List of (event_label, mean_attention_weight) tuples, sorted descending.
        """
        attn_received = attention.mean(axis=0)  # (L,)
        L = min(len(attn_received), len(event_labels))
        attn_received = attn_received[:L]

        top_indices = np.argsort(attn_received)[::-1][:n]
        return [(event_labels[i], float(attn_received[i])) for i in top_indices]
