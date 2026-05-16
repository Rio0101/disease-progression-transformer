#!/usr/bin/env python3
"""
Preprocess synthetic EHR data: build vocabulary, normalize labs, create splits.

Usage:
    python scripts/preprocess.py --data-dir data/synthetic --output-dir data/processed
"""

import argparse
import os
import pickle
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

from src.data.preprocessing import (
    LabNormalizer,
    Vocabulary,
    preprocess_patient_sequences,
    temporal_train_val_test_split,
)
from src.data.schema import ALL_CODES
from src.utils.helpers import set_seed


def main():
    parser = argparse.ArgumentParser(description="Preprocess EHR data for training")
    parser.add_argument("--data-dir", default="data/synthetic",
                        help="Directory containing patients/events/labels parquet files")
    parser.add_argument("--output-dir", default="data/processed",
                        help="Directory to write processed outputs")
    parser.add_argument("--max-seq-len", type=int, default=128)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    # Load raw data
    print(f"Loading data from {args.data_dir}...")
    patients_df = pd.read_parquet(os.path.join(args.data_dir, "patients.parquet"))
    events_df = pd.read_parquet(os.path.join(args.data_dir, "events.parquet"))
    labels_df = pd.read_parquet(os.path.join(args.data_dir, "labels.parquet"))
    print(f"Loaded {len(patients_df)} patients, {len(events_df)} events")

    # Split patients first (to avoid data leakage in normalizer fitting)
    import hashlib
    def split_bucket(pid, seed):
        key = f"{pid}_{seed}"
        h = int(hashlib.md5(key.encode()).hexdigest(), 16)
        return (h % 10000) / 10000.0

    patient_ids = patients_df["patient_id"].tolist()
    train_pids, val_pids, test_pids = set(), set(), set()
    for pid in patient_ids:
        bucket = split_bucket(pid, args.seed)
        if bucket < args.test_ratio:
            test_pids.add(pid)
        elif bucket < args.test_ratio + args.val_ratio:
            val_pids.add(pid)
        else:
            train_pids.add(pid)

    print(f"Split: {len(train_pids)} train / {len(val_pids)} val / {len(test_pids)} test patients")

    # Build vocabulary from all codes
    print("Building vocabulary...")
    vocab = Vocabulary()
    vocab.build_from_codes(ALL_CODES)
    print(f"Vocabulary size: {len(vocab)}")

    # Fit lab normalizer on TRAINING events only
    print("Fitting lab normalizer on training data...")
    train_events = events_df[events_df["patient_id"].isin(train_pids)]
    lab_norm = LabNormalizer()
    lab_norm.fit(train_events)

    # Preprocess all splits
    print("Building patient sequences...")
    train_patients = patients_df[patients_df["patient_id"].isin(train_pids)]
    val_patients = patients_df[patients_df["patient_id"].isin(val_pids)]
    test_patients = patients_df[patients_df["patient_id"].isin(test_pids)]

    train_seqs = preprocess_patient_sequences(
        events_df, train_patients, labels_df, vocab, lab_norm, args.max_seq_len)
    val_seqs = preprocess_patient_sequences(
        events_df, val_patients, labels_df, vocab, lab_norm, args.max_seq_len)
    test_seqs = preprocess_patient_sequences(
        events_df, test_patients, labels_df, vocab, lab_norm, args.max_seq_len)

    print(f"Sequences: {len(train_seqs)} train / {len(val_seqs)} val / {len(test_seqs)} test")

    # Save outputs
    print(f"Saving to {args.output_dir}...")
    vocab.save(os.path.join(args.output_dir, "vocabulary.json"))
    lab_norm.save(os.path.join(args.output_dir, "lab_normalizer.pkl"))

    with open(os.path.join(args.output_dir, "train_sequences.pkl"), "wb") as f:
        pickle.dump(train_seqs, f)
    with open(os.path.join(args.output_dir, "val_sequences.pkl"), "wb") as f:
        pickle.dump(val_seqs, f)
    with open(os.path.join(args.output_dir, "test_sequences.pkl"), "wb") as f:
        pickle.dump(test_seqs, f)

    print("Preprocessing complete.")


if __name__ == "__main__":
    main()
