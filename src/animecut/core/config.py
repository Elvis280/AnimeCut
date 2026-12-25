"""Centralized paths, YAML configuration loading, and structured logging."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT_DIR / "config"
TEMPLATES_DIR = ROOT_DIR / "templates"
PROJECTS_DIR = ROOT_DIR / "projects"
OUTPUT_DIR = ROOT_DIR / "output"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"
LOGS_DIR = ROOT_DIR / "logs"

SETTINGS_PATH = CONFIG_DIR / "settings.yaml"
MODELS_PATH = CONFIG_DIR / "models.yaml"


def ensure_workspace_dirs() -> None:
    for d in (PROJECTS_DIR, OUTPUT_DIR, MODELS_DIR, ASSETS_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_settings() -> dict[str, Any]:
    return _load_yaml(SETTINGS_PATH)


def load_models_config() -> dict[str, Any]:
    return _load_yaml(MODELS_PATH)


def get_logger(name: str = "animecut") -> logging.Logger:
    ensure_workspace_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh = logging.FileHandler(LOGS_DIR / "animecut.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger
