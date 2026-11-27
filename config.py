"""Central configuration for the AI Smart Traffic Management System."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Model paths (auto-resolve existing weights if present)
MODELS_DIR = BASE_DIR / "models"
VEHICLE_MODEL_PATH = BASE_DIR / "yolov8n.pt"
HELMET_MODEL_PATH = MODELS_DIR / "helmet.pt"
PLATE_MODEL_PATH = MODELS_DIR / "license_plate.pt"
AMBULANCE_MODEL_PATH = MODELS_DIR / "ambulance.pt"

# Storage paths
EVIDENCE_DIR = BASE_DIR / "evidence"
DB_PATH = BASE_DIR / "database" / "traffic_system.db"

# 4-way intersection lanes
LANES = ("North", "East", "South", "West")

# Vehicle weights for congestion scoring
VEHICLE_WEIGHTS = {
    "bike": 1.0,
    "motorcycle": 1.0,
    "car": 2.0,
    "bus": 3.0,
    "truck": 3.0,
}

# Signal timing parameters (seconds)
T_MIN = 10.0
T_MAX = 60.0
T_YELLOW = 3.0
TIME_PER_UNIT = 2.5

# Emergency preemption threshold
AMBULANCE_CONF_THRESHOLD = 0.75

# Violation detection parameters
HELMET_IOU_THRESHOLD = 0.10
