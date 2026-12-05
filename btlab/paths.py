"""Where btlab keeps its files.

When packaged as btlab.exe everything lives next to the EXE, so the data cache and
logs keep growing in one place no matter where it is started from:

    btlab.exe
    btlab_config.yaml   <- markets & settings (created on first run)
    data_cache/         <- all downloaded history (parquet), only ever appended to
    reports/            <- HTML reports
    logs/               <- btlab.log, results_history.csv, data_log.csv, history.html
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def app_dir() -> Path:
    if os.environ.get("BTLAB_HOME"):
        return Path(os.environ["BTLAB_HOME"])
    if getattr(sys, "frozen", False):  # PyInstaller EXE
        return Path(sys.executable).resolve().parent
    return Path.cwd()


APP = app_dir()
CACHE = APP / "data_cache"
REPORTS = APP / "reports"
LOGS = APP / "logs"
CONFIG = APP / "btlab_config.yaml"


def ensure() -> None:
    for d in (CACHE, REPORTS, LOGS):
        d.mkdir(parents=True, exist_ok=True)
