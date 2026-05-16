"""
Schema constants: clinical codes, token vocabulary, and column name definitions.
"""

# ---------------------------------------------------------------------------
# Clinical code sets
# ---------------------------------------------------------------------------
DIAGNOSIS_CODES = [f"D{i:03d}" for i in range(1, 51)]   # 50 codes
MEDICATION_CODES = [f"MED{i:03d}" for i in range(1, 21)]  # 20 codes
LAB_CODES = [f"LAB{i:03d}" for i in range(1, 11)]          # 10 codes
PROCEDURE_CODES = [f"PROC{i:03d}" for i in range(1, 11)]   # 10 codes

ALL_CODES = DIAGNOSIS_CODES + MEDICATION_CODES + LAB_CODES + PROCEDURE_CODES  # 90 codes

# ---------------------------------------------------------------------------
# Event types
# ---------------------------------------------------------------------------
EVENT_TYPES = ["diagnosis", "medication", "lab", "procedure"]
EVENT_TYPE_TO_IDX = {t: i for i, t in enumerate(EVENT_TYPES)}
LAB_TYPE_IDX = EVENT_TYPE_TO_IDX["lab"]  # 2

# ---------------------------------------------------------------------------
# Special vocabulary tokens
# ---------------------------------------------------------------------------
PAD_TOKEN = "<PAD>"   # index 0
UNK_TOKEN = "<UNK>"   # index 1
CLS_TOKEN = "<CLS>"   # index 2

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, CLS_TOKEN]
PAD_IDX = 0
UNK_IDX = 1
CLS_IDX = 2

# ---------------------------------------------------------------------------
# Column name constants (used in DataFrames and PatientSequence fields)
# ---------------------------------------------------------------------------
PATIENT_ID_COL = "patient_id"
EVENT_TIME_COL = "event_time"
EVENT_TYPE_COL = "event_type"
EVENT_CODE_COL = "event_code"
EVENT_VALUE_COL = "event_value"
SURVIVAL_TIME_COL = "time_to_event"
EVENT_OCCURRED_COL = "event_occurred"
STAGE_6M_COL = "disease_stage_t6m"
STAGE_12M_COL = "disease_stage_t12m"

# ---------------------------------------------------------------------------
# Model / dataset hyperparameters
# ---------------------------------------------------------------------------
MAX_SEQ_LEN = 128
NUM_EVENT_TYPES = 4
NUM_SPECIAL_TOKENS = len(SPECIAL_TOKENS)  # 3
# Total vocab = 90 codes + 3 special = 93; round up to 94 for safety
VOCAB_SIZE = len(ALL_CODES) + NUM_SPECIAL_TOKENS + 1  # 94
