"""Два дополнительных анализа основного набора (после score.py).

    python scripts/confounds.py data/main_bank

1. Глубина и расстояние до вопроса. В основном наборе они связаны: чем глубже версия, тем раньше
   она записана. При фиксированной глубине расстояние всё же меняется (посторонние ходы между
   записями, слоты-помехи, упоминания значений), поэтому их влияние можно разделить. Берутся вопросы
   о внутренних версиях (1 ≤ k ≤ n − 2: без текущего значения и без v1, у которых свой краевой
   эффект), формат лога. Расстояние — число ходов диалога от записи версии до вопроса, выраженное
   в «шагах»: делится на средний прирост расстояния на одну версию. Оценки:
   а) логистическая регрессия «верно ~ k + расстояние + способ + n + m», средние предельные эффекты
      одного шага глубины при том же расстоянии и одного шага расстояния при той же глубине;
   б) без модели: в клетках (n, k, способ) — «дальше медианы» минус «ближе медианы»; в клетках
      (n, способ, полоса расстояния) — «глубже» минус «мельче».
2. Порядковые вопросы и правило подсчёта исправлений. Для каждого порядкового вопроса строится ответ
   по другому правилу: ошибочные записи (исправленные следующей версией) не считаются. Вопрос
   «чувствителен к правилу», если этот ответ отличается от эталона. Сравниваются точность на
   чувствительных и нечувствительных вопросах в одних клетках (n, k, направление) и доля ошибок,
   совпадающих с ответом по другому правилу, против доли такого же сдвига на нечувствительных вопросах.

Интервалы — 95 %, бутстреп по сценариям. Результат: results/<набор>/confounds.md.
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stmbench.paths import results_dir  # noqa: E402

ITERS_REG = 400
ITERS = 2000


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def f2(x, sign=False):
    if x is None:
        return "—"
    return (f"{x:+.2f}" if sign else f"{x:.2f}").replace(".", ",").replace("-", "−")


def share(rows, pred):
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def version(r):
    lab = r.get("label") or ""
    return int(lab[1:]) if lab.startswith("V") and lab[1:].isdigit() else None


def boot(rows, stat, iters=ITERS, seed=0):
    by = defaultdict(list)
    for r in rows:
        by[r["sid"]].append(r)
    sids = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(iters):
        v = stat([r for s in (rng.choice(sids) for _ in sids) for r in by[s]])
        if v is not None:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def ci(rows, stat, sign=True, iters=ITERS):
    v = stat(rows)
    if v is None:
        return "—"
    lo, hi = boot(rows, stat, iters)
    return f"{f2(v, sign)} [{f2(lo, sign)}; {f2(hi, sign)}]"


# ---------------------------------------------------------------- 1. глубина и расстояние
SIG = ["ordinal", "relative", "event_value"]  # базовый способ — через описание события


def design(rows):
    X = [[1.0, r["k"], r["dist"],
          *[float(r["sigma"] == s) for s in SIG],
          float(r["n"] == 5), float(r["n"] == 10), float(r["m"] == 2), float(r["m"] == 4)] for r in rows]
    return np.array(X), np.array([float(r["cls"] == "correct") for r in rows])


def logit_fit(X, y, iters=30, ridge=1e-3):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        w = p * (1 - p) + 1e-9
        H = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * b)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def ame(rows):
    """Средние предельные эффекты одного шага глубины и одного шага расстояния (в долях)."""
    if len(rows) < 50:
        return None
    X, y = design(rows)
    if y.min() == y.max():
        return None
    b = logit_fit(X, y)
    out = []
    for col in (1, 2):
        X1 = X.copy()
        X1[:, col] += 1
        out.append(float(np.mean(1 / (1 + np.exp(-X1 @ b)) - 1 / (1 + np.exp(-X @ b)))))
    return out


def cell_diff(rows, cell_key, split_val):
    """Среднее по клеткам: точность (значение выше медианы клетки) − (ниже медианы)."""
    cells = defaultdict(list)
    for r in rows:
        cells[cell_key(r)].append(r)
    diffs, ws = [], []
    for rr in cells.values():
        vals = sorted(split_val(r) for r in rr)
        med = vals[len(vals) // 2]
        hi = [r for r in rr if split_val(r) > med]
        lo = [r for r in rr if split_val(r) < med]
        if len(hi) >= 3 and len(lo) >= 3:
            diffs.append(share(hi, lambda r: r["cls"] == "correct") - share(lo, lambda r: r["cls"] == "correct"))
            ws.append(len(hi) + len(lo))
    return sum(d * w for d, w in zip(diffs, ws)) / sum(ws) if ws else None


# ---------------------------------------------------------------- 2. правило подсчёта исправлений
def alt_version(s, q):
    """Версия, которую дал бы подсчёт без ошибочных записей (None — если такого элемента нет)."""
    n = s["n"]
    bad = {i - 1 for i in range(2, n + 1) if s["chain"][i - 1]["change"] == "correction"}  # ошибочные v_{i-1}
    clean = [v for v in range(1, n + 1) if v not in bad]
    if q["direction"] == "start":
        j = q["gold_version"]  # «j-м по счёту»
        return clean[j - 1] if j <= len(clean) else None
    k = q["k"]  # «k изменений назад»: от текущего значения назад по цепочке без ошибочных записей
    return clean[-1 - k] if k < len(clean) else None


def main(set_dir):
    rdir = results_dir(set_dir)
    with open(os.path.join(set_dir, "scenarios.jsonl"), encoding="utf-8") as f:
        scen = {s["id"]: s for s in map(json.loads, f)}
    qinfo = {q["qid"]: q for s in scen.values() for q in s["questions"]}
    dist = {}
    with open(os.path.join(set_dir, "items.jsonl"), encoding="utf-8") as f:
        for x in f:
            it = json.loads(x)
            if it["fmt"] == "log" and it.get("dist_turns") is not None:
                dist[it["qid"]] = it["dist_turns"]
    models = {}
    for p in sorted(glob.glob(os.path.join(rdir, "*__scored.jsonl"))):
        parts = os.path.basename(p)[: -len("__scored.jsonl")].split("__")
        if len(parts) == 2 and parts[0] != "mock":
            models[parts[1]] = load(p)

    def macro(rows):
        by = defaultdict(list)
        for r in rows:
            by[(r["n"], r["k"])].append(r["cls"] == "correct")
        return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else None
    order = sorted(models, key=lambda m: -macro([r for r in models[m] if r["qtype"] == "depth" and r["fmt"] == "log"]))

    # шаг расстояния: средний прирост расстояния на одну версию при фиксированном n (внутри сценария)
    incs = []
    for s in scen.values():
        dq = {q["k"]: dist[q["qid"]] for q in s["questions"] if q["qtype"] == "depth" and q["qid"] in dist}
        incs += [dq[k + 1] - dq[k] for k in dq if k + 1 in dq]
    step = sum(incs) / len(incs)

    L = [f"# Дополнительные анализы: {os.path.basename(os.path.normpath(set_dir))}", "",
         "В квадратных скобках — 95 % интервал бутстрепом по сценариям.", ""]

    # ------------------------------------------------ 1
    inner_q = [q for q in qinfo.values() if q["qtype"] == "depth" and q["qid"] in dist
               and 1 <= q["k"] <= q["gold_version"] + q["k"] - 2]
    ks = np.array([q["k"] for q in inner_q], float)
    ds = np.array([dist[q["qid"]] for q in inner_q], float)
    L += ["## 1. Глубина и расстояние до вопроса", "",
          f"Вопросы о внутренних версиях (1 ≤ k ≤ n − 2), формат «лог»: {len(inner_q)} вопросов. Расстояние — число "
          f"ходов от записи версии до вопроса; один шаг расстояния = {step:.1f} хода (средний прирост расстояния на одну "
          f"версию внутри сценария). Корреляция глубины и расстояния: {np.corrcoef(ks, ds)[0, 1]:.2f} "
          f"(по всем вопросам о глубине — {np.corrcoef([q['k'] for q in qinfo.values() if q['qtype'] == 'depth' and q['qid'] in dist], [dist[q['qid']] for q in qinfo.values() if q['qtype'] == 'depth' and q['qid'] in dist])[0, 1]:.2f}). "
          "При фиксированных n и k стандартное отклонение расстояния — "
          f"{np.mean([np.std([dist[q['qid']] for q in inner_q if (q['k'], q['gold_version']) == key]) for key in {(q['k'], q['gold_version']) for q in inner_q}]):.1f} хода.",
          "",
          "Логистическая регрессия «верно ~ k + расстояние + способ + n + m»; в таблице — средние предельные эффекты "
          "(изменение доли верных ответов): «глубина» — на одну версию глубже при том же расстоянии, «расстояние» — на "
          "один шаг дальше при той же глубине. Справа — то же без модели: разность точности выше и ниже медианы "
          "внутри клеток (n, k, способ) для расстояния и (n, способ, полоса расстояния в 2 шага) для глубины.", "",
          "| Модель | Глубина (регрессия) | Расстояние (регрессия) | Расстояние: дальше − ближе | Глубина: глубже − мельче |",
          "|---|---|---|---|---|"]
    reg = {}
    for m in order:
        rows = [dict(r, dist=dist[r["qid"]] / step) for r in models[m]
                if r["qtype"] == "depth" and r["fmt"] == "log" and 1 <= r["k"] <= r["n"] - 2 and r["qid"] in dist]
        a = ame(rows)
        reg[m] = a
        cis = [boot(rows, lambda rr, i=i: (ame(rr) or [None, None])[i], ITERS_REG) for i in (0, 1)]
        cells = [f"{f2(a[i], True)} [{f2(cis[i][0], True)}; {f2(cis[i][1], True)}]" for i in (0, 1)]
        far = ci(rows, lambda rr: cell_diff(rr, lambda r: (r["n"], r["k"], r["sigma"]), lambda r: r["dist"]))
        deep = ci(rows, lambda rr: cell_diff(rr, lambda r: (r["n"], r["sigma"], int(r["dist"] // 2)), lambda r: r["k"]))
        L.append(f"| {m} | {cells[0]} | {cells[1]} | {far} | {deep} |")
        print(m, "1 готово", flush=True)
    L.append("")

    # ------------------------------------------------ 2
    L += ["## 2. Порядковые вопросы и правило подсчёта исправлений", "",
          "Для порядкового вопроса строится ответ по другому правилу: ошибочные записи (исправленные следующей "
          "версией) не считаются. «Чувствительный» вопрос — ответ по другому правилу отличается от эталона.", "",
          "Столбцы: точность порядковых вопросов в середине цепочки (2 ≤ k ≤ n − 2) отдельно для нечувствительных и "
          "чувствительных вопросов и точность вопросов «через описание события» о тех же версиях тех же сценариев; "
          "«разность с поправкой» — по всем порядковым вопросам: (порядковый − через описание) на чувствительных "
          "минус то же на нечувствительных, по клеткам (n, k, направление), где есть оба вида (сценарии с исправлениями "
          "труднее в целом, поправка оставляет вклад правила подсчёта); «по другому правилу» — доля ответов версией, "
          "которую даёт подсчёт без ошибочных записей, среди чувствительных вопросов; «сдвиг на нечувств.» — доля "
          "ответов, сдвинутых на одну версию в ту же сторону (от начала — на более новую, от текущего — на более "
          "старую), среди нечувствительных (контроль).", ""]
    for fmt, title in (("log", "лог"), ("facts", "список фактов")):
        ords = [r for r in models[order[0]] if r["fmt"] == fmt and r["qtype"] == "depth" and r["sigma"] == "ordinal"]
        sens = [r for r in ords if alt_version(scen[r["sid"]], qinfo[r["qid"]]) not in (None, r["gold_version"])]
        mid = [r for r in ords if 2 <= r["k"] <= r["n"] - 2]
        L += [f"### Формат «{title}»", "",
              f"Порядковых вопросов: {len(ords)}, чувствительных к правилу: {len(sens)} "
              f"(от начала: {sum(1 for r in sens if r['direction'] == 'start')}, от текущего: "
              f"{sum(1 for r in sens if r['direction'] == 'end')}); в середине цепочки — {len(mid)}, из них "
              f"чувствительных {sum(1 for r in mid if r in sens)}.", "",
              "| Модель | Середина: порядк., нечувств. | Середина: порядк., чувств. | Середина: через описание | "
              "Разность с поправкой | По другому правилу | Сдвиг на нечувств. |",
              "|---|---|---|---|---|---|---|"]
        for m in order:
            desc = {(r["sid"], r["k"]): r["cls"] == "correct" for r in models[m]
                    if r["fmt"] == fmt and r["qtype"] == "depth" and r["sigma"] == "event_desc"}
            rows = [dict(r, alt=alt_version(scen[r["sid"]], qinfo[r["qid"]]), desc=desc.get((r["sid"], r["k"])))
                    for r in models[m] if r["fmt"] == fmt and r["qtype"] == "depth" and r["sigma"] == "ordinal"]
            for r in rows:
                r["sens"] = r["alt"] not in (None, r["gold_version"])

            def did(rr):
                """(порядк. − описание) на чувствительных − то же на нечувствительных, по клеткам."""
                c = defaultdict(lambda: ([], []))
                for r in rr:
                    if r["desc"] is not None:
                        c[(r["n"], r["k"], r["direction"])][int(r["sens"])].append((r["cls"] == "correct") - r["desc"])
                cc = [(sum(b) / len(b) - sum(a) / len(a), len(a) + len(b)) for a, b in c.values() if a and b]
                return sum(d * w for d, w in cc) / sum(w for _, w in cc) if cc else None
            md = [r for r in rows if 2 <= r["k"] <= r["n"] - 2]
            ok = lambda r: r["cls"] == "correct"  # noqa: E731
            i_rows = [r for r in rows if not r["sens"]]
            shift = share(i_rows, lambda r: version(r) == r["gold_version"] + (1 if r["direction"] == "start" else -1))
            L.append(f"| {m} | {f2(share([r for r in md if not r['sens']], ok))} | {f2(share([r for r in md if r['sens']], ok))} | "
                     f"{f2(share([r for r in md if r['desc'] is not None], lambda r: r['desc']))} | {ci(rows, did)} | "
                     f"{ci([r for r in rows if r['sens']], lambda rr: share(rr, lambda r: version(r) == r['alt']), sign=False)} | {f2(shift)} |")
        L.append("")

    text = "\n".join(L) + "\n"
    with open(os.path.join(rdir, "confounds.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
