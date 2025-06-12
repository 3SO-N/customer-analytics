"""
Utility module — logging setup, directory creation, and timestamps
"""

import os
import logging
from datetime import datetime

# Project root directory
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def setup_logging(log_level=logging.INFO):
    """Set up the logging system for the project"""
    log_dir = os.path.join(BASE_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, f"session_{get_timestamp()}.log")

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    logging.info("Logging system initialized successfully")


def ensure_dirs():
    """Create all required directories if they do not exist"""
    dirs = [
        os.path.join(BASE_DIR, "data"),
        os.path.join(BASE_DIR, "outputs", "videos"),
        os.path.join(BASE_DIR, "outputs", "heatmaps"),
        os.path.join(BASE_DIR, "outputs", "reports"),
        os.path.join(BASE_DIR, "logs"),
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    logging.info("All required directories have been verified")


def get_timestamp():
    """Return the current timestamp in a format suitable for filenames"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
