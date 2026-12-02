"""Итоги проверки эталонов на выборке и вопросы, допускающие второе прочтение.

    python scripts/review_check.py data/main_bank

1) Сводка по заполненному review_sample/review.csv: по группам — сколько эталонов верны и сколько
   вопросов однозначны.
2) Вопросы, эталон которых — ошибочная запись (версия, сразу исправленная следующей), заданные без
   правила подсчёта: относительный способ («предыдущий», «первоначальный») и способ через
   следующее значение («до варианта X», где X — исправление). Для них возможно второе прочтение —
   ближайшая неошибочная версия. Считается, сколько таких вопросов во всём наборе и как часто
   модели отвечают версией второго прочтения (формат лога и фактов).
Результат — results/<набор>/review.md.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stmbench.paths import results_dir  # noqa: E402

GROUP_ORDER = ["прямой", "порядковый", "относительный", "через следующее значение",
               "через описание события", "ложная предпосылка", "о забытом значении"]


def bad_versions(s):
    """Ошибочные записи: v_{i-1}, если v_i — исправление."""
    return {i - 1 for i in range(2, s["n"] + 1) if s["chain"][i - 1]["change"] == "correction"}


def second_reading(s, q):
    """Версия второго прочтения или None, если вопрос однозначен."""
    if q["sigma"] not in ("relative", "event_value") or q["qtype"] == "false_premise":
        return None
    bad = bad_versions(s)
    g = q["gold_version"]
    if g not in bad:
        return None
    clean = [v for v in range(1, s["n"] + 1) if v not in bad]
    if q["sigma"] == "relative" and g == 1:  # «первоначальный»: первая неошибочная запись
        return clean[0]
    prev = [v for v in clean if v < g]  # «предыдущий», «до варианта X»: предыдущая неошибочная
    return prev[-1] if prev else None


def main(set_dir):
    out = []
    # ---- 1. сводка по review.csv
    p = os.path.join(set_dir, "review_sample", "review.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig"), delimiter=";"))
    by = defaultdict(Counter)
    for r in rows:
        g = r["группа"]
        by[g]["всего"] += 1
        by[g]["верен"] += r["эталон верен (да/нет)"].strip().lower() == "да"
        by[g]["неоднозначен"] += r["ответ однозначен (да/нет)"].strip().lower() == "нет"
    out += ["# Проверка эталонов на выборке", "",
            f"Выборка: {len(rows)} вопросов (review_sample/review.csv).", "",
            "| Группа | Вопросов | Эталон верен | Допускает второе прочтение |", "|---|---|---|---|"]
    tot = Counter()
    for g in GROUP_ORDER:
        c = by[g]
        tot.update(c)
        out.append(f"| {g} | {c['всего']} | {c['верен']} | {c['неоднозначен']} |")
    out.append(f"| всего | {tot['всего']} | {tot['верен']} | {tot['неоднозначен']} |")
    notes = [r for r in rows if r["комментарий"].strip()]
    if notes:
        out += ["", "Замечания:", ""]
        out += [f"- №{r['№']} ({r['qid']}, {r['группа']}): {r['комментарий'].strip()}" for r in notes]

    # ---- 2. второе прочтение во всём наборе
    scen = {}
    for x in open(os.path.join(set_dir, "scenarios.jsonl"), encoding="utf-8"):
        s = json.loads(x)
        scen[s["id"]] = s
    alt, cnt = {}, Counter()
    for s in scen.values():
        for q in s["questions"]:
            if q["sigma"] in ("relative", "event_value") and q["qtype"] != "false_premise":
                cnt[(q["qtype"], q["sigma"])] += 1
            a = second_reading(s, q)
            if a is not None:
                alt[q["qid"]] = (a, q)
    amb = Counter((q["qtype"], q["sigma"]) for _, q in alt.values())
    out += ["", "# Вопросы со вторым прочтением во всём наборе", "",
            "Эталон — ошибочная запись (сразу исправленная следующей версией), а в тексте вопроса нет правила "
            "подсчёта; второе прочтение — ближайшая неошибочная версия.", "",
            "| Тип вопроса | Способ | Таких вопросов | Всего вопросов этого способа |", "|---|---|---|---|"]
    for (qt, sg), c in sorted(amb.items()):
        out.append(f"| {qt} | {sg} | {c} | {cnt[(qt, sg)]} |")
    out.append(f"| всего | | {sum(amb.values())} | {sum(cnt.values())} |")

    out += ["", "## Ответы моделей на эти вопросы", "",
            "Доли ответов: эталон / версия второго прочтения / прочее. Для вопросов о забытом значении эталон — отказ.", "",
            "| Модель | Формат | Вопросов | Эталон | Второе прочтение | Прочее |", "|---|---|---|---|---|---|"]
    rdir = results_dir(set_dir)
    for f in sorted(glob.glob(os.path.join(rdir, "*__scored.jsonl"))):
        name = os.path.basename(f)[: -len("__scored.jsonl")]
        if name.count("__") != 1:  # только основной прогон каждой модели
            continue
        model = name.split("__")[1]
        res = defaultdict(Counter)
        for x in open(f, encoding="utf-8"):
            r = json.loads(x)
            if r["qid"] not in alt:
                continue
            a, q = alt[r["qid"]]
            c = res[r["fmt"]]
            c["n"] += 1
            if r["cls"] == "correct":
                c["gold"] += 1
            elif r.get("label") == f"V{a}":
                c["alt"] += 1
            else:
                c["other"] += 1
        for fmt in ("log", "facts"):
            c = res[fmt]
            if c["n"]:
                out.append(f"| {model} | {fmt} | {c['n']} | {c['gold'] / c['n']:.2f} | "
                           f"{c['alt'] / c['n']:.2f} | {c['other'] / c['n']:.2f} |")
    # ---- 3. точность при зачёте обоих прочтений
    def macro(rows, ok):
        by = defaultdict(list)
        for r in rows:
            by[(r["n"], r["k"])].append(ok(r))
        return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else None

    def strict(r):
        return r["cls"] == "correct"

    def lenient(r):
        return strict(r) or (r["qid"] in alt and r.get("label") == f"V{alt[r['qid']][0]}")

    def acc(rows, ok):
        return sum(map(ok, rows)) / len(rows) if rows else None

    out += ["", "## Точность по вопросам о глубине при зачёте обоих прочтений", "",
            "Формула 2.2 (среднее по парам n, k); «отн.» и «через знач.» — доли верных ответов относительного способа "
            "и способа через следующее значение. Слева — основной подсчёт, справа — с зачётом второго прочтения.", "",
            "| Модель | Формат | Все | Все, оба прочтения | Отн. | Отн., оба | Через знач. | Через знач., оба |",
            "|---|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(os.path.join(rdir, "*__scored.jsonl"))):
        name = os.path.basename(f)[: -len("__scored.jsonl")]
        if name.count("__") != 1:
            continue
        model = name.split("__")[1]
        rs = [json.loads(x) for x in open(f, encoding="utf-8")]
        for fmt in ("log", "facts"):
            d = [r for r in rs if r["fmt"] == fmt and r["qtype"] == "depth"]
            rel = [r for r in d if r["sigma"] == "relative"]
            ev = [r for r in d if r["sigma"] == "event_value"]
            vals = [macro(d, strict), macro(d, lenient), acc(rel, strict), acc(rel, lenient),
                    acc(ev, strict), acc(ev, lenient)]
            out.append(f"| {model} | {fmt} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")

    path = os.path.join(rdir, "review.md")
    open(path, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("->", path)


if __name__ == "__main__":
    main(sys.argv[1])
