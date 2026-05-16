"""
Generate synthetic longitudinal EHR data for 2,000 patients with realistic
disease progression patterns across three trajectory types:
  - Trajectory A: Stable → Mild deterioration (40%)
  - Trajectory B: Rapid deterioration with complications (30%)
  - Trajectory C: Remission after treatment (30%)

Output (parquet):
  data/synthetic/patients.parquet
  data/synthetic/events.parquet
  data/synthetic/labels.parquet
"""

import os
import sys
import random
import numpy as np
import pandas as pd

# Ensure the project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

RANDOM_SEED = 42
N_PATIENTS = 2000
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "synthetic")

# Disease trajectories
TRAJECTORY_A = "stable_mild"       # 40% — Stable → Mild deterioration
TRAJECTORY_B = "rapid_deterioration"  # 30% — Rapid deterioration with complications
TRAJECTORY_C = "remission"         # 30% — Remission after treatment

# Clinical code sets
DIAGNOSIS_CODES = [f"D{i:03d}" for i in range(1, 51)]
MEDICATION_CODES = [f"MED{i:03d}" for i in range(1, 21)]
LAB_CODES = [f"LAB{i:03d}" for i in range(1, 11)]
PROCEDURE_CODES = [f"PROC{i:03d}" for i in range(1, 11)]

# Trajectory-specific diagnosis/medication/procedure pools
TRAJ_A_DIAGNOSES = ["D001", "D002", "D005", "D010", "D015", "D020", "D025"]
TRAJ_B_DIAGNOSES = ["D003", "D004", "D006", "D011", "D016", "D021", "D030", "D035"]
TRAJ_C_DIAGNOSES = ["D007", "D008", "D012", "D017", "D022", "D026", "D040"]

TRAJ_A_MEDS = ["MED001", "MED002", "MED005", "MED010"]
TRAJ_B_MEDS = ["MED003", "MED004", "MED006", "MED011", "MED015", "MED018"]
TRAJ_C_MEDS = ["MED007", "MED008", "MED012", "MED016", "MED019"]

TRAJ_A_PROCS = ["PROC001", "PROC002", "PROC005"]
TRAJ_B_PROCS = ["PROC003", "PROC004", "PROC006", "PROC007", "PROC008"]
TRAJ_C_PROCS = ["PROC001", "PROC009", "PROC010"]


def lab_trend(lab_code: str, time_days: float, trajectory: str, noise_std: float = 0.3) -> float:
    """
    Generate a lab value for a given lab code, time, and trajectory.
    Each lab has a base range; trajectory adds a drift over time.
    """
    rng = np.random.default_rng(int(abs(hash(lab_code))) % (2**31))
    base_mean = rng.uniform(1.0, 5.0)
    base_std = 0.5

    # Normalize time to [0,1] over 730 days
    t_norm = time_days / 730.0

    if trajectory == TRAJECTORY_A:
        # Mild linear deterioration (small positive drift for most labs)
        drift = 0.3 * t_norm
    elif trajectory == TRAJECTORY_B:
        # Rapid deterioration: exponential-like increase then plateau
        drift = 1.5 * (1 - np.exp(-3 * t_norm))
    else:  # TRAJECTORY_C: remission
        # Rises initially then decreases back toward baseline
        drift = 1.2 * t_norm * np.exp(-2 * t_norm)

    value = base_mean + drift + np.random.normal(0, base_std + noise_std)
    return max(0.01, value)  # lab values are positive


def determine_disease_stage(trajectory: str, time_months: float) -> int:
    """Return disease stage (0=mild, 1=moderate, 2=severe) at a given time."""
    if trajectory == TRAJECTORY_A:
        if time_months <= 6:
            return 0
        elif time_months <= 12:
            probs = [0.7, 0.25, 0.05]
        else:
            probs = [0.5, 0.4, 0.1]
    elif trajectory == TRAJECTORY_B:
        if time_months <= 6:
            probs = [0.2, 0.5, 0.3]
        else:
            probs = [0.05, 0.35, 0.6]
    else:  # TRAJECTORY_C
        if time_months <= 6:
            probs = [0.3, 0.5, 0.2]
        else:
            probs = [0.6, 0.3, 0.1]
    return np.random.choice([0, 1, 2], p=probs)


def generate_patient_events(
    patient_id: str,
    trajectory: str,
    baseline_severity: int,
    rng: np.random.Generator,
) -> list:
    """Generate a list of clinical events for one patient."""
    # Number of events scales with trajectory severity
    if trajectory == TRAJECTORY_A:
        n_events = rng.integers(20, 55)
    elif trajectory == TRAJECTORY_B:
        n_events = rng.integers(35, 81)
    else:
        n_events = rng.integers(25, 65)

    # Observation window
    max_days = 730

    # Sample event times (irregular, clustered around healthcare visits)
    # Model visits as Poisson process with trajectory-dependent rate
    if trajectory == TRAJECTORY_B:
        rate = n_events / max_days * 1.5
    else:
        rate = n_events / max_days

    # Generate visit days (clustered)
    n_visits = max(5, n_events // 4)
    visit_days = sorted(rng.uniform(0, max_days, n_visits))

    event_times = []
    for v in visit_days:
        # 1-5 events per visit
        n_ev = rng.integers(1, 6)
        for _ in range(n_ev):
            t = v + rng.uniform(-2, 2)
            event_times.append(max(0, min(max_days, t)))

    # Trim to target count
    event_times = sorted(event_times[:n_events])
    if len(event_times) < n_events:
        extra = sorted(rng.uniform(0, max_days, n_events - len(event_times)))
        event_times = sorted(event_times + list(extra))

    events = []
    # Select trajectory-specific code pools
    if trajectory == TRAJECTORY_A:
        diag_pool = TRAJ_A_DIAGNOSES
        med_pool = TRAJ_A_MEDS
        proc_pool = TRAJ_A_PROCS
    elif trajectory == TRAJECTORY_B:
        diag_pool = TRAJ_B_DIAGNOSES
        med_pool = TRAJ_B_MEDS
        proc_pool = TRAJ_B_PROCS
    else:
        diag_pool = TRAJ_C_DIAGNOSES
        med_pool = TRAJ_C_MEDS
        proc_pool = TRAJ_C_PROCS

    # Event type probability distribution
    if trajectory == TRAJECTORY_B:
        type_probs = [0.20, 0.30, 0.35, 0.15]  # more labs and meds for rapid deterioration
    elif trajectory == TRAJECTORY_C:
        type_probs = [0.20, 0.35, 0.30, 0.15]  # more meds (treatment)
    else:
        type_probs = [0.25, 0.25, 0.35, 0.15]

    for t in event_times:
        etype = rng.choice(["diagnosis", "medication", "lab", "procedure"], p=type_probs)

        if etype == "diagnosis":
            code = rng.choice(diag_pool)
            value = np.nan
            category = "clinical"
        elif etype == "medication":
            code = rng.choice(med_pool)
            value = np.nan
            category = "treatment"
        elif etype == "lab":
            code = rng.choice(LAB_CODES)
            # 20% missing
            if rng.random() < 0.20:
                value = np.nan
            else:
                value = lab_trend(code, t, trajectory, noise_std=0.25)
            category = "laboratory"
        else:  # procedure
            code = rng.choice(proc_pool)
            value = np.nan
            category = "procedure"

        events.append({
            "patient_id": patient_id,
            "event_time": round(float(t), 2),
            "event_type": etype,
            "event_code": code,
            "event_value": value,
            "event_category": category,
        })

    return events


def compute_survival_outcome(trajectory: str, baseline_severity: int, rng: np.random.Generator):
    """Compute time_to_event and event_occurred for a patient."""
    if trajectory == TRAJECTORY_A:
        # Low event rate
        event_prob = 0.15 + 0.05 * baseline_severity
        base_time = rng.exponential(scale=600)
    elif trajectory == TRAJECTORY_B:
        event_prob = 0.55 + 0.10 * baseline_severity
        base_time = rng.exponential(scale=250)
    else:  # TRAJECTORY_C
        event_prob = 0.20 + 0.05 * baseline_severity
        base_time = rng.exponential(scale=500)

    event_occurred = rng.random() < event_prob
    time_to_event = min(730.0, base_time + rng.normal(0, 30))
    time_to_event = max(30.0, time_to_event)
    return float(time_to_event), bool(event_occurred)


def generate_synthetic_ehr(seed: int = RANDOM_SEED) -> tuple:
    """
    Generate synthetic EHR data for N_PATIENTS patients.
    Returns (patients_df, events_df, labels_df).
    """
    np.random.seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)

    patients = []
    all_events = []
    labels = []

    # Assign trajectories according to proportions
    n_a = int(N_PATIENTS * 0.40)
    n_b = int(N_PATIENTS * 0.30)
    n_c = N_PATIENTS - n_a - n_b

    trajectories = (
        [TRAJECTORY_A] * n_a
        + [TRAJECTORY_B] * n_b
        + [TRAJECTORY_C] * n_c
    )
    rng.shuffle(trajectories)

    for i, trajectory in enumerate(trajectories):
        patient_id = f"P{i+1:05d}"
        age = int(rng.integers(30, 80))
        gender = rng.choice(["M", "F"])
        baseline_severity = int(rng.integers(0, 4))

        patients.append({
            "patient_id": patient_id,
            "age": age,
            "gender": gender,
            "baseline_severity": baseline_severity,
            "trajectory": trajectory,
        })

        # Generate events
        pat_rng = np.random.default_rng(seed + i)
        events = generate_patient_events(patient_id, trajectory, baseline_severity, pat_rng)
        all_events.extend(events)

        # Survival outcome
        surv_rng = np.random.default_rng(seed + i + N_PATIENTS)
        time_to_event, event_occurred = compute_survival_outcome(
            trajectory, baseline_severity, surv_rng
        )

        # Disease stage at 6m and 12m
        stage_rng = np.random.default_rng(seed + i + 2 * N_PATIENTS)
        stage_6m = determine_disease_stage(trajectory, 6.0)
        stage_12m = determine_disease_stage(trajectory, 12.0)

        labels.append({
            "patient_id": patient_id,
            "time_to_event": time_to_event,
            "event_occurred": event_occurred,
            "disease_stage_t6m": stage_6m,
            "disease_stage_t12m": stage_12m,
        })

    patients_df = pd.DataFrame(patients)
    events_df = pd.DataFrame(all_events)
    labels_df = pd.DataFrame(labels)

    return patients_df, events_df, labels_df


def main():
    print(f"Generating synthetic EHR data for {N_PATIENTS} patients...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    patients_df, events_df, labels_df = generate_synthetic_ehr(seed=RANDOM_SEED)

    # Save to parquet
    patients_path = os.path.join(OUTPUT_DIR, "patients.parquet")
    events_path = os.path.join(OUTPUT_DIR, "events.parquet")
    labels_path = os.path.join(OUTPUT_DIR, "labels.parquet")

    patients_df.to_parquet(patients_path, index=False)
    events_df.to_parquet(events_path, index=False)
    labels_df.to_parquet(labels_path, index=False)

    print(f"Saved {len(patients_df)} patients to {patients_path}")
    print(f"Saved {len(events_df)} events to {events_path}")
    print(f"Saved {len(labels_df)} label records to {labels_path}")

    # Print summary statistics
    print("\n=== Summary Statistics ===")
    print(f"Patients: {len(patients_df)}")
    print(f"Trajectory distribution:\n{patients_df['trajectory'].value_counts()}")
    print(f"\nEvents per patient: min={events_df.groupby('patient_id').size().min()}, "
          f"max={events_df.groupby('patient_id').size().max()}, "
          f"mean={events_df.groupby('patient_id').size().mean():.1f}")
    print(f"\nEvent type distribution:\n{events_df['event_type'].value_counts()}")
    missing_lab = events_df[events_df['event_type'] == 'lab']['event_value'].isna().mean()
    print(f"\nMissing lab values: {missing_lab:.1%}")
    print(f"\nEvent rate: {labels_df['event_occurred'].mean():.1%}")
    print(f"\nDisease stage (6m) distribution:\n{labels_df['disease_stage_t6m'].value_counts().sort_index()}")
    print(f"\nDisease stage (12m) distribution:\n{labels_df['disease_stage_t12m'].value_counts().sort_index()}")


if __name__ == "__main__":
    main()
