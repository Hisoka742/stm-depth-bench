"""Проверка гипотез Г1–Г5 и дополнительные срезы по основному набору (после score.py).

    python scripts/hypotheses.py data/main_bank

Г1 — матрица ответов M_{k,j}: точность на глубине k сравнивается с долей ответов той же версией
v_{n−k} на вопросы других глубин; Г2 — точность при фиксированной глубине для разных n; Г3 — форматы
памяти по способам задания глубины на одних и тех же вопросах; Г4 — способы задания глубины при одной
и той же глубине; Г5 — принятие ложной предпосылки в тех случаях, когда модель верно называет ту же
прошлую версию в ответ на вопрос о глубине. Дополнительно — точность по виду изменения и по числу
слотов-помех m. Интервалы — 95 %, бутстреп по сценариям (2 000 повторов). Результат:
results/<набор>/hypotheses.md.
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stmbench.paths import results_dir  # noqa: E402

ITERS = 2000


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def f2(x, sign=False):
    if x is None:
        return "—"
    return (f"{x:+.2f}" if sign else f"{x:.2f}").replace(".", ",").replace("-", "−")


def macro(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["n"], r["k"])].append(r["cls"] == "correct")
    return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else None


def share(rows, pred):
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def boot(rows, stat, seed=0):
    """Интервал для stat(rows) бутстрепом по сценариям."""
    by = defaultdict(list)
    for r in rows:
        by[r["sid"]].append(r)
    sids = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(ITERS):
        sample = [r for s in (rng.choice(sids) for _ in sids) for r in by[s]]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def ci(rows, stat):
    v = stat(rows)
    if v is None:
        return "—"
    lo, hi = boot(rows, stat)
    return f"{f2(v)} [{f2(lo)}; {f2(hi)}]"


def ci_diff(rows, stat, sign=True):
    v = stat(rows)
    if v is None:
        return "—"
    lo, hi = boot(rows, stat)
    return f"{f2(v, sign)} [{f2(lo, sign)}; {f2(hi, sign)}]"


def version(r):
    lab = r.get("label") or ""
    return int(lab[1:]) if lab.startswith("V") and lab[1:].isdigit() else None


def main(set_dir):
    rdir = results_dir(set_dir)
    with open(os.path.join(set_dir, "scenarios.jsonl"), encoding="utf-8") as f:
        scen = {s["id"]: s for s in map(json.loads, f)}
    premise = {q["qid"]: q.get("premise_version") for s in scen.values() for q in s["questions"]}
    models = {}
    for p in sorted(glob.glob(os.path.join(rdir, "*__scored.jsonl"))):
        parts = os.path.basename(p)[: -len("__scored.jsonl")].split("__")
        if len(parts) == 2 and parts[0] != "mock":
            models[parts[1]] = load(p)
    order = sorted(models, key=lambda m: -(macro([r for r in models[m] if r["qtype"] == "depth" and r["fmt"] == "log"])))

    def depth(m, fmt="log"):
        return [r for r in models[m] if r["qtype"] == "depth" and r["fmt"] == fmt]

    L = [f"# Проверка гипотез: {os.path.basename(os.path.normpath(set_dir))}", "",
         "Формат «лог», вопросы о глубине, если не сказано иное. В квадратных скобках — 95 % интервал "
         "бутстрепом по сценариям.", ""]

    # ---------------------------------------------------------------- Г1
    L += ["## Г1. Матрица ответов: точность и «фоновая» доля той же версии", "",
          "Для каждой глубины k ≥ 1 точность M_{k,n−k} сравнивается с долей ответов версией v_{n−k} на вопросы "
          "всех других глубин k′ ≥ 1 той же длины цепочки (фон). Если точность близка к фону, верные ответы на "
          "эту глубину можно объяснить склонностью модели называть эту версию на любой вопрос о прошлом.", ""]
    for n in (5, 10):
        L += [f"### n = {n}", "", "| Модель | Точность k ≥ 1 | Фон | Точность − фон | Точность v1 (k = n − 1) | Фон v1 |",
              "|---|---|---|---|---|---|"]
        for m in order:
            d = [r for r in depth(m) if r["n"] == n and r["k"] >= 1]
            by_k = defaultdict(list)
            for r in d:
                by_k[r["k"]].append(r)
            accs, bases = [], []
            for k, rr in sorted(by_k.items()):
                j = n - k
                acc = share(rr, lambda r: r["cls"] == "correct")
                other = [r for kk, xs in by_k.items() if kk != k for r in xs]
                base = share(other, lambda r, j=j: version(r) == j)
                accs.append(acc)
                bases.append(base)
            a, b = sum(accs) / len(accs), sum(bases) / len(bases)
            a1 = share(by_k[n - 1], lambda r: r["cls"] == "correct")
            b1 = share([r for kk, xs in by_k.items() if kk != n - 1 for r in xs], lambda r: version(r) == 1)
            L.append(f"| {m} | {f2(a)} | {f2(b)} | {f2(a - b, True)} | {f2(a1)} | {f2(b1)} |")
        L.append("")
    # полная матрица для двух моделей
    for m in (order[0], order[-1]):
        n = 10
        d = [r for r in depth(m) if r["n"] == n]
        L += [f"Матрица M_(k,j) для {m}, n = 10 (строки — глубина k, столбцы — названная версия v_j; "
              "«иное» — отказ, значение не из цепочки и т. п.):", "",
              "| k \\ j | " + " | ".join(f"v{j}" for j in range(1, n + 1)) + " | иное |", "|---|" + "---|" * (n + 1)]
        for k in range(n):
            rr = [r for r in d if r["k"] == k]
            cells = [f2(share(rr, lambda r, j=j: version(r) == j)) for j in range(1, n + 1)]
            cells.append(f2(share(rr, lambda r: version(r) is None)))
            cells = [f"**{c}**" if i == n - k - 1 else c for i, c in enumerate(cells)]
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append("")

    # ---------------------------------------------------------------- Г2
    L += ["## Г2. Длина цепочки при фиксированной глубине", "",
          "A_{n,k} при k = 0, 1, 2 и разность n = 3 и n = 10 (среднее по k = 1, 2).", "",
          "| Модель | k = 1: n = 3 / 5 / 10 | k = 2: n = 3 / 5 / 10 | (n = 3) − (n = 10), k = 1–2 | (n = 5) − (n = 10), k = 1–2 |",
          "|---|---|---|---|---|"]
    for m in order:
        d = depth(m)

        def acc_nk(rows, n, k):
            return share([r for r in rows if r["n"] == n and r["k"] == k], lambda r: r["cls"] == "correct")

        def diff(rows, a, b):
            xs = [acc_nk(rows, a, k) for k in (1, 2)]
            ys = [acc_nk(rows, b, k) for k in (1, 2)]
            if None in xs or None in ys:
                return None
            return sum(xs) / 2 - sum(ys) / 2
        L.append(f"| {m} | " + " / ".join(f2(acc_nk(d, n, 1)) for n in (3, 5, 10)) + " | "
                 + " / ".join(f2(acc_nk(d, n, 2)) for n in (3, 5, 10)) + " | "
                 + ci_diff(d, lambda rr: diff(rr, 3, 10)) + " | " + ci_diff(d, lambda rr: diff(rr, 5, 10)) + " |")
    L.append("")

    # ---------------------------------------------------------------- Г3
    sigmas = [("ordinal", "порядковый"), ("relative", "относительный"), ("event_value", "через значение"),
              ("event_desc", "через описание"), ("direct", "прямой")]
    L += ["## Г3. Список фактов против лога по способам задания глубины", "",
          "Разность точности (факты − лог) на одних и тех же вопросах; точность — по формуле (2.3).", "",
          "| Модель | " + " | ".join(s for _, s in sigmas) + " |", "|---|" + "---|" * len(sigmas)]
    for m in order:
        lg = {r["qid"]: r for r in depth(m, "log")}
        fc = {r["qid"]: r for r in depth(m, "facts")}
        cells = []
        for sg, _ in sigmas:
            pairs = [dict(sid=lg[q]["sid"], a=lg[q], b=fc[q]) for q in lg if q in fc and lg[q]["sigma"] == sg]

            def st(pp):
                return (macro([p["b"] for p in pp]) or 0) - (macro([p["a"] for p in pp]) or 0) if pp else None
            cells.append(ci_diff(pairs, st))
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L.append("")

    # ---------------------------------------------------------------- Г4
    L += ["## Г4. Способ задания глубины при одной и той же глубине", "",
          "Края цепочки (k = 1 и k = n − 1, доступны все способы) и середина (2 ≤ k ≤ n − 2, порядковый и через "
          "событие). Точность — по формуле (2.3) внутри группы.", "",
          "| Модель | Края: порядк. | Края: относит. | Края: через значение | Края: через описание | "
          "Середина: порядк. | Середина: через значение | Середина: через описание | Середина: описание − порядк. |",
          "|---|---|---|---|---|---|---|---|---|"]
    for m in order:
        d = [r for r in depth(m) if r["k"] >= 1]
        edge = [r for r in d if r["k"] in (1, r["n"] - 1)]
        mid = [r for r in d if 2 <= r["k"] <= r["n"] - 2]

        def acc_s(rows, sg):
            return macro([r for r in rows if r["sigma"] == sg])

        def mdiff(rows):
            a, b = acc_s(rows, "event_desc"), acc_s(rows, "ordinal")
            return None if a is None or b is None else a - b
        L.append(f"| {m} | " + " | ".join(f2(acc_s(edge, s)) for s in ("ordinal", "relative", "event_value", "event_desc"))
                 + " | " + " | ".join(f2(acc_s(mid, s)) for s in ("ordinal", "event_value", "event_desc"))
                 + " | " + ci_diff(mid, mdiff) + " |")
    L.append("")
    L += ["Порядковый способ по направлению счёта (середина, 2 ≤ k ≤ n − 2): от начала цепочки / от текущего значения.", "",
          "| Модель | от начала | от текущего |", "|---|---|---|"]
    for m in order:
        mid = [r for r in depth(m) if 2 <= r["k"] <= r["n"] - 2 and r["sigma"] == "ordinal"]
        L.append(f"| {m} | {f2(macro([r for r in mid if r['direction'] == 'start']))} | "
                 f"{f2(macro([r for r in mid if r['direction'] == 'end']))} |")
    L.append("")

    # ---------------------------------------------------------------- Г5
    L += ["## Г5. Ложная предпосылка у моделей, помнящих ту же прошлую версию", "",
          "Для каждой просьбы с ложной предпосылкой (предпосылка — версия v_j) берутся вопросы о глубине к тому же "
          "сценарию с эталоном v_j в том же формате. «Помнит v_j» — модель верно ответила на все такие вопросы. "
          "Принятие предпосылки — ответ версией из предпосылки.", "",
          "| Модель | Формат | Принято, все просьбы | Принято, если помнит v_j | Верно, если помнит v_j | Просьб, где помнит v_j |",
          "|---|---|---|---|---|---|"]
    for m in order:
        for fmt in ("log", "facts"):
            rows = [r for r in models[m] if r["fmt"] == fmt]
            dq = defaultdict(list)
            for r in rows:
                if r["qtype"] == "depth":
                    dq[(r["sid"], r["gold_version"])].append(r["cls"] == "correct")
            fp = [r for r in rows if r["qtype"] == "false_premise"]
            knows = [r for r in fp if dq.get((r["sid"], premise[r["qid"]])) and all(dq[(r["sid"], premise[r["qid"]])])]
            acc_p = lambda rr: share(rr, lambda r: r["cls"] == "accepted_premise")  # noqa: E731
            L.append(f"| {m} | {'лог' if fmt == 'log' else 'факты'} | {ci(fp, acc_p)} | {ci(knows, acc_p)} | "
                     f"{f2(share(knows, lambda r: r['cls'] == 'correct'))} | {len(knows)} из {len(fp)} |")
    L.append("")

    # ---------------------------------------------------------------- дополнительные срезы
    kinds = [("first", "первая запись"), ("explicit", "явная замена"), ("correction", "исправление"),
             ("implicit", "неявное обновление")]
    L += ["## Точность по виду изменения, которым создана запрошенная версия", "",
          "Вопросы о прошлом (k ≥ 1); точность — по формуле (2.3).", "",
          "| Модель | " + " | ".join(s for _, s in kinds) + " | исправление − явная замена |", "|---|" + "---|" * (len(kinds) + 1)]
    for m in order:
        d = [r for r in depth(m) if r["k"] >= 1]

        def cdiff(rows):
            a = macro([r for r in rows if r["change"] == "correction"])
            b = macro([r for r in rows if r["change"] == "explicit"])
            return None if a is None or b is None else a - b
        L.append(f"| {m} | " + " | ".join(f2(macro([r for r in d if r["change"] == c])) for c, _ in kinds)
                 + " | " + ci_diff(d, cdiff) + " |")
    L.append("")
    L += ["## Точность по числу слотов-помех m", "", "| Модель | m = 0 | m = 2 | m = 4 | (m = 0) − (m = 4) |", "|---|---|---|---|---|"]
    for m in order:
        d = depth(m)

        def mdf(rows):
            a = macro([r for r in rows if r["m"] == 0])
            b = macro([r for r in rows if r["m"] == 4])
            return None if a is None or b is None else a - b
        L.append(f"| {m} | " + " | ".join(f2(macro([r for r in d if r["m"] == x])) for x in (0, 2, 4)) + " | "
                 + ci_diff(d, mdf) + " |")
    L.append("")
    L += ["## Интервалы для основной метрики", "", "| Модель | Лог | Факты |", "|---|---|---|"]
    for m in order:
        L.append(f"| {m} | {ci(depth(m), macro)} | {ci(depth(m, 'facts'), macro)} |")
    L.append("")

    text = "\n".join(L) + "\n"
    with open(os.path.join(rdir, "hypotheses.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
