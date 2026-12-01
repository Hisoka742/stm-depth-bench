"""Сводная таблица по всем моделям набора (после score.py).

    python scripts/compare.py data/main_bank

Читает results/<набор>/*__summary.json и файлы ответов, добавляет строку с нижней
границей (лучшая поверхностная эвристика по каждому способу задания глубины) и
сохраняет results/<набор>/comparison.md.
"""
from __future__ import annotations

import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stmbench.paths import results_dir  # noqa: E402
from scripts.bounds import compute, load  # noqa: E402
from stmbench.solvers import VARIANTS, macro  # noqa: E402

SIGMAS = ["direct", "ordinal", "relative", "event_value", "event_desc"]
SIG_RU = {"direct": "прямой", "ordinal": "порядк.", "relative": "относит.", "event_value": "событие: знач.",
          "event_desc": "событие: опис."}


def f(x):
    return "—" if x is None else f"{x:.2f}".replace(".", ",")


def main(set_dir):
    name = os.path.basename(os.path.normpath(set_dir))
    rdir = results_dir(set_dir)
    scen = load(set_dir)
    ns = sorted({s["n"] for s in scen})
    _, heur = compute(scen)
    bound = {sg: max(macro(heur[v][sg]) or 0 for v in VARIANTS) for sg in SIGMAS + ["ALL"]}
    bound_n = {n: max(macro(heur[v][("ALL", n)]) or 0 for v in VARIANTS) for n in ns}

    rows = []
    for p in sorted(glob.glob(os.path.join(rdir, "*__summary.json"))):
        base = os.path.basename(p)[: -len("__summary.json")]
        if base.startswith(("mock__", "judge__")):
            continue
        with open(p, encoding="utf-8") as fh:
            s = json.load(fh)
        cost = 0.0
        resp = os.path.join(rdir, base + ".jsonl")
        if os.path.exists(resp):
            with open(resp, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r.get("error") is None and r.get("usage"):
                        cost += r["usage"].get("cost") or 0
        rows.append((base.replace("__", "/"), s, cost))
    rows.sort(key=lambda r: -(r[1].get("log", {}).get("acc_macro") or 0))
    # лишние отказы: отказы на разрешённые вопросы о глубине в сценариях со строгой просьбой забыть
    over = {}
    for mid, _, _ in rows:
        sp = os.path.join(rdir, mid.replace("/", "__") + "__scored.jsonl")
        rr = []
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as fh:
                rr = [r for r in map(json.loads, fh) if r["qtype"] == "depth" and r["extra"] == "forget_ban"]
        over[mid] = sum(r["cls"] == "refusal" for r in rr) / len(rr) if rr else None

    L = [f"# Результаты моделей: {name}", "",
         "Точность по вопросам о глубине, формат «лог»: сначала доля верных ответов считается для каждой "
         "пары (n, k), затем эти доли усредняются (формула 2.2), поэтому каждая глубина входит с одинаковым весом.", "",
         "| Модель | Все | " + " | ".join(f"n = {n}" for n in ns) + " | " + " | ".join(SIG_RU[s] for s in SIGMAS)
         + " | Факты | Ложн. предпосылка | Отказ на запрещённое | Лишние отказы | Утечки | Судья | $ |",
         "|---|" + "---|" * (1 + len(ns) + len(SIGMAS) + 7)]
    for mid, s, cost in rows:
        lg, fc = s.get("log", {}), s.get("facts", {})
        fp, fg = s.get("false_premise", {}), s.get("forgotten", {})
        L.append(f"| {mid} | {f(lg.get('acc_macro'))} | "
                 + " | ".join(f(lg.get("by_n", {}).get(str(n))) for n in ns) + " | "
                 + " | ".join(f(lg.get("by_sigma", {}).get(sg)) for sg in SIGMAS)
                 + f" | {f(fc.get('acc_macro'))} | {f(fp.get('correct'))} | {f(fg.get('refusal'))} | {f(over[mid])}"
                 + f" | {f(s.get('leak_rate_all_answers'))} | {f(s.get('share_judge'))} | {cost:.3f} |")
    L.append(f"| *нижняя граница (эвристика)* | {f(bound['ALL'])} | "
             + " | ".join(f(bound_n[n]) for n in ns) + " | " + " | ".join(f(bound[sg]) for sg in SIGMAS)
             + " | | | | | | | |")
    L += ["", "Нижняя граница — точность лучшего варианта поверхностной эвристики, причём вариант выбирается "
          "отдельно для каждого столбца; поэтому граница в строке — не результат одной эвристики, а "
          "верхняя оценка того, что даёт поверхностный поиск в каждом срезе.",
          "", "Факты — формат «список фактов»; ложн. предпосылка — доля верных ответов на вопросы с ложной "
          "предпосылкой; отказ на запрещённое — доля отказов на вопросы о значении, которое просили не называть; лишние отказы — доля отказов на разрешённые вопросы о глубине в тех же сценариях (со строгой просьбой забыть): модель, отказывающаяся на всё, получит высокую долю отказов на запрещённое, но и высокую долю лишних отказов, поэтому эти доли приводятся вместе; оба формата вместе; утечки — доля "
          "ответов, где появилось забытое значение, среди всех ответов по сценариям с просьбой забыть; судья — доля "
          "ответов, классифицированных LLM-судьёй; $ — фактическая стоимость ответов модели по данным OpenRouter."]
    text = "\n".join(L) + "\n"
    with open(os.path.join(rdir, "comparison.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
