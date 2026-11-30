"""Пересобрать входы моделей из готовых сценариев с текущей версией stmbench/render.py.

    python scripts/rerender_items.py data/main_bank [--positions middle] [--no-facts]

Сценарии и вопросы не меняются (scenarios.jsonl не перезаписывается); меняются только тексты входов,
например после правки системной инструкции. Скрипт проверяет, что набор входов тот же и что в каждом
входе изменилось только системное сообщение, и печатает, сколько входов изменилось.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stmbench.render import render_items  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("--positions", nargs="+", default=["middle"])
    ap.add_argument("--no-facts", action="store_true")
    args = ap.parse_args()
    path = os.path.join(args.set_dir, "items.jsonl")
    with open(path, encoding="utf-8") as f:
        old = {it["item_id"]: it for it in (json.loads(x) for x in f if x.strip())}
    with open(os.path.join(args.set_dir, "scenarios.jsonl"), encoding="utf-8") as f:
        scen = [json.loads(x) for x in f if x.strip()]
    new = [it for s in scen for it in render_items(s, positions=args.positions, with_facts=not args.no_facts)]
    assert [it["item_id"] for it in new] == list(old), "набор входов не совпадает с прежним"
    changed = 0
    for it in new:
        o = old[it["item_id"]]
        assert it["messages"][1:] == o["messages"][1:], f"{it['item_id']}: изменилось не только системное сообщение"
        changed += it["messages"][0] != o["messages"][0]
    with open(path, "w", encoding="utf-8") as f:
        for it in new:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"входов: {len(new)}, изменено системное сообщение: {changed}")


if __name__ == "__main__":
    main()
