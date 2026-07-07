"""Configuration for PEP bearing fault diagnosis system (Public Demo Version)."""

import os

# ── Paths ───────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")

# ── Signal Processing ───────────────────────────────────────
FS = 48000          # Sampling frequency (Hz)
WINDOW_SIZE = 2048  # Sliding window length
STRIDE = 512        # Sliding window stride

# ── Bearing Parameters (SKF 6205-2RS JEM - CWRU Equivalent) ─
D = 39.04   # Pitch diameter (mm)
d = 7.94    # Ball diameter (mm)
n = 9       # Number of rolling elements
phi = 0.0   # Contact angle (degrees)
RPM = 1772  # Rotational speed (CWRU load 1)

# ── Model ───────────────────────────────────────────────────
# NOTE: Using 10 classes here to map the CWRU public dataset demo. 
# The original paper uses 6 classes for the private industrial dataset.
NUM_CLASSES = 10  
BASE_FILTERS = 32
LSTM_HIDDEN = 48
LSTM_LAYERS = 1
BIDIRECTIONAL = False
DROPOUT = 0.3
ATTN_HEADS = 4

# ── Training & PEP Agent Routing ────────────────────────────
BATCH_SIZE = 128
EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
RANDOM_SEED = 42

# Trigger threshold for dynamic cognitive routing (Paper Eq. 7 & 8)
TAU_ENT = 0.85  

# ── LLM API (Local Deployment using vLLM for Qwen2.5) ───────
# Default points to a local OpenAI-compatible endpoint hosting Qwen2.5-7B
API_TOKEN = os.environ.get("LOCAL_LLM_AUTH_TOKEN", "sk-local-dev")
API_BASE = os.environ.get("LOCAL_LLM_BASE_URL", "http://localhost:8000/v1")
API_MODEL = os.environ.get("LOCAL_LLM_MODEL", "qwen2.5-7b-instruct")

# ── Class Names (CWRU Demo) ─────────────────────────────────
CLASS_NAMES = [
    "Ball_007", "Ball_014", "Ball_021",
    "IR_007", "IR_014", "IR_021",
    "OR_007", "OR_014", "OR_021",
    "Normal",
]