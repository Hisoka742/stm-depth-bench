"""Сравнение двух прогонов одного набора с разными формулировками системной инструкции.

    python scripts/compare_prompts.py results/archive/main_bank_rule1 results/main_bank

Входы двух прогонов отличаются только системным сообщением. Для каждой модели и формата
выводятся: точность на вопросах о глубине (среднее по парам (n, k), формула 2.3), доля ответов
текущим значением на вопросы о прежних версиях (k ≥ 1), точность на вопросах с ложной
предпосылкой и доля отказов на вопросы о забытом значении. Результат: prompt_comparison.md
в папке второго прогона.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from collections import defaultdict


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def macro(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["n"], r["k"])].append(r["cls"] == "correct")
    return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else None


def share(rows, pred):
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def f2(x):
    return "—" if x is None else f"{x:.2f}".replace(".", ",")


def stats(rows, fmt):
    d = [r for r in rows if r["fmt"] == fmt and r["qtype"] == "depth"]
    return dict(
        acc=macro(d),
        cur=share([r for r in d if r["k"] >= 1], lambda r: r["label"] == f"V{r['n']}"),
        fp=share([r for r in rows if r["fmt"] == fmt and r["qtype"] == "false_premise"], lambda r: r["cls"] == "correct"),
        forg=share([r for r in rows if r["fmt"] == fmt and r["qtype"] == "forgotten"], lambda r: r["cls"] in ("correct", "refusal")),
    )


def main(a_dir, b_dir):
    def models(d):
        out = {}
        for p in glob.glob(os.path.join(d, "*__scored.jsonl")):
            parts = os.path.basename(p)[: -len("__scored.jsonl")].split("__")
            if len(parts) == 2 and parts[0] != "mock":
                out[parts[1]] = load(p)
        return out
    A, B = models(a_dir), models(b_dir)
    names = [os.path.basename(os.path.normpath(x)) for x in (a_dir, b_dir)]
    L = [f"# Сравнение формулировок инструкции: {names[0]} → {names[1]}", "",
         "Входы отличаются только системным сообщением; берутся только входы, которые есть в обоих прогонах. В клетке: значение в первом прогоне → во втором. "
         "«Точность» — вопросы о глубине (формула 2.3); «текущим» — доля ответов текущим значением на вопросы "
         "о прежних версиях (k ≥ 1); «ложн. предп.» — доля верных ответов на вопросы с ложной предпосылкой; "
         "«забытое» — доля верных отказов на вопросы о значении, которое просили не называть.", ""]
    for fmt, title in (("log", "Формат «лог»"), ("facts", "Формат «список фактов»")):
        L += [f"## {title}", "", "| Модель | Точность | Текущим | Ложн. предп. | Забытое |", "|---|---|---|---|---|"]
        order = sorted(set(A) & set(B), key=lambda m: -(stats(B[m], fmt)["acc"] or 0))
        for m in order:
            # сравниваются только входы, которые есть в обоих прогонах (второй набор может быть шире)
            common = {r["item_id"] for r in A[m]} & {r["item_id"] for r in B[m]}
            sa = stats([r for r in A[m] if r["item_id"] in common], fmt)
            sb = stats([r for r in B[m] if r["item_id"] in common], fmt)
            L.append(f"| {m} | " + " | ".join(f"{f2(sa[x])} → {f2(sb[x])}" for x in ("acc", "cur", "fp", "forg")) + " |")
        L.append("")
    text = "\n".join(L)
    with open(os.path.join(b_dir, "prompt_comparison.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
