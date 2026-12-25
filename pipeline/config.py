"""Centralized paths, constants, and logging for the AMV Generation Engine."""

import logging
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent

INPUT_DIR = WORKSPACE / "input"
RAW_LEGACY_DIR = WORKSPACE / "raw videos"
PROCESSED_DIR = WORKSPACE / "processed_sources"
LIBRARY_DIR = WORKSPACE / "library"
KEYFRAMES_DIR = LIBRARY_DIR / "keyframes"
MUSIC_DIR = WORKSPACE / "music"
SFX_DIR = WORKSPACE / "sfx"
STYLE_DIR = WORKSPACE / "style reference"
EXPORT_DIR = WORKSPACE / "export"
LOGS_DIR = WORKSPACE / "logs"

DB_PATH = LIBRARY_DIR / "engine.db"
LOG_FILE = LOGS_DIR / "engine.log"

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def ensure_directories() -> None:
    for d in (
        INPUT_DIR,
        RAW_LEGACY_DIR,
        PROCESSED_DIR,
        LIBRARY_DIR,
        KEYFRAMES_DIR,
        MUSIC_DIR,
        SFX_DIR,
        STYLE_DIR,
        EXPORT_DIR,
        LOGS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def get_logger(name: str = "amv_engine") -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger
