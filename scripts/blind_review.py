"""Файл для проверки эталонов вслепую: диалоги выборки без разметки версий и без эталонов.

    python scripts/blind_review.py data/main_bank

Берёт вопросы из review_sample/review.csv и пишет review_sample/blind.md: для каждого сценария —
реплики диалога по номерам (К — клиент, Б — банк), посторонние обмены на общие банковские темы
свёрнуты в «(…)», под диалогом — только тексты вопросов. Проверяющий записывает свои ответы, затем
они сравниваются с эталонами (review_sample/dialogs.md, key.md). Ответы проверяющего, по которым
заполнен review.csv, — review_sample/answers_llm.txt (проверку выполнила языковая модель).
"""
from __future__ import annotations

import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main(set_dir):
    scen = {}
    with open(os.path.join(set_dir, "scenarios.jsonl"), encoding="utf-8") as f:
        for x in f:
            s = json.loads(x)
            scen[s["id"]] = s
    rd = os.path.join(set_dir, "review_sample")
    with open(os.path.join(rd, "review.csv"), encoding="utf-8-sig") as f:
        rows = list(csv.reader(f, delimiter=";"))[1:]
    byq = {}
    for r in rows:
        byq.setdefault(r[1].split("-")[0], []).append(r)
    out = ["# Проверка эталонов вслепую", "",
           "Диалоги без разметки версий и без эталонов; посторонние обмены свёрнуты в «(…)». "
           "Для каждого вопроса запишите ответ по тексту диалога и отметьте, если вопрос можно понять по-разному.", ""]
    for sid in sorted(byq):
        s = scen[sid]
        pos = s["positions"][0] if s.get("positions") else "middle"
        pf = s["pos_filler"]
        cut = {"start": 0, "middle": len(pf) // 2, "end": len(pf)}[pos]
        blocks = [dict(kind="intro", turns=s["intro"])] + pf[:cut] + s["region"] + pf[cut:]
        out.append(f"## {sid} (n = {s['n']})")
        out.append("")
        i = 0
        for b in blocks:
            if b.get("kind") == "filler":
                i += len(b["turns"])
                out.append("(…)")
                continue
            for role, text in b["turns"]:
                i += 1
                out.append(f"{i}{'К' if role == 'u' else 'Б'}: {text}")
        out.append("")
        for r in byq[sid]:
            out.append(f"- №{r[0]} [{r[2]}] {r[6]}")
        out.append("")
    p = os.path.join(rd, "blind.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("->", p)


if __name__ == "__main__":
    main(sys.argv[1])
