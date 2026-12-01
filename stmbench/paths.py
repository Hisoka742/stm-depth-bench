"""Пути к результатам: results/<набор> для основных наборов, results/archive/<набор> для архивных
(наборы в data/archive/)."""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def results_dir(set_dir: str) -> str:
    set_dir = os.path.normpath(os.path.abspath(set_dir))
    name = os.path.basename(set_dir)
    if os.path.basename(os.path.dirname(set_dir)) == "archive":
        return os.path.join(ROOT, "results", "archive", name)
    return os.path.join(ROOT, "results", name)
