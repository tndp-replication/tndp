"""Shared main-run settings used when a saved design state is unavailable."""
from pathlib import Path
from .config import resolve_parameters as _resolve_parameters

SEED = None
DATA_DIR = None
DEVICE = None
DTYPE = None
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "runs" / "main_optimization"

ETA_U_OVERRIDE = None
ETA_L_OVERRIDE = None
T_U_OVERRIDE = None
T_L_OVERRIDE = None
MU_OVERRIDE = None
EPSILON1_OVERRIDE = None
EPSILON2_OVERRIDE = None
MAX_DESIGN_ITERATIONS_OVERRIDE = None
# None inherits environment; positive value overrides; 0 disables clipping.
GRADIENT_CLIP_NORM_OVERRIDE = None
INITIAL_HEADWAY_MIN = None  # None uses env.f0; scalar applies to all lines
# Optional activation checkpointing (same forward/gradient, recomputes lower
# calls in backward to reduce GPU memory). Keep setting fixed across tests.
CHECKPOINT_LOWER = False
CPU_THREADS = None  # None keeps PyTorch default
PRINT_EVERY = 10
EXPORT_FINAL_ASSIGNMENT = True


def resolve_parameters(env, **overrides):
    """Resolve the main experiment profile, with optional call-specific overrides."""
    if overrides.get('checkpoint_lower') is None:
        overrides['checkpoint_lower'] = CHECKPOINT_LOWER
    return _resolve_parameters(env, **overrides)
