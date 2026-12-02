"""Ответы с рассуждением против ответов без рассуждения на одних и тех же входах (после score.py).

    python scripts/compare_reasoning.py data/main_bank deepseek-v4.1-flash reasoning-low
    python scripts/compare_reasoning.py data/archive/main_bank_rule1 gpt-6.1-terra reasoning-low

Берутся только входы, на которые есть ответ в обоих условиях. Выводятся точность на вопросах о
глубине (формула 2.3) в целом и по способам задания глубины с интервалом разности (бутстреп по
сценариям), ложная предпосылка, отказ на запрещённое значение, лишние отказы, число токенов
рассуждения, обрывы по ограничению длины и стоимость. Результат дописывается в
results/<набор>/reasoning.md (раздел на модель).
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


def diff_ci(a_rows, b_rows, stat):
    A, B = defaultdict(list), defaultdict(list)
    for r in a_rows:
        A[r["sid"]].append(r)
    for r in b_rows:
        B[r["sid"]].append(r)
    sids = sorted(set(A) | set(B))
    rng = random.Random(0)
    vals = []
    for _ in range(ITERS):
        ss = [rng.choice(sids) for _ in sids]
        x, y = stat([r for s in ss for r in B[s]]), stat([r for s in ss for r in A[s]])
        if x is not None and y is not None:
            vals.append(x - y)
    vals.sort()
    if not vals:
        return "—"
    d = stat(b_rows) - stat(a_rows)
    return f"{f2(d, True)} [{f2(vals[int(0.025 * len(vals))], True)}; {f2(vals[int(0.975 * len(vals)) - 1], True)}]"


def main(set_dir, model, tag):
    rdir = results_dir(set_dir)
    rp = glob.glob(os.path.join(rdir, f"*__{model}__{tag}__scored.jsonl"))[0]
    bp = rp.replace(f"__{tag}__scored", "__scored")
    R, B = load(rp), load(bp)
    raw = {r["item_id"]: r for r in load(rp.replace("__scored", ""))}
    ids = {r["item_id"] for r in R} & {r["item_id"] for r in B}
    R = [r for r in R if r["item_id"] in ids]
    B = [r for r in B if r["item_id"] in ids]
    sids = sorted({r["sid"] for r in R})
    us = [raw[i].get("usage") or {} for i in ids if i in raw]
    reas = [((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) for u in us]
    trunc = sum(1 for i in ids if raw.get(i, {}).get("finish_reason") == "length")
    cost = sum(u.get("cost") or 0 for u in us)

    L = [f"## {model}: {tag} ({os.path.basename(os.path.normpath(set_dir))})", "",
         f"Общих входов: {len(ids)} ({len(sids)} сценариев; вопросов о глубине: "
         f"{sum(1 for r in R if r['qtype'] == 'depth')}). Токенов рассуждения на ответ: в среднем {sum(reas) / len(reas):.0f}, "
         f"медиана {sorted(reas)[len(reas) // 2]}, максимум {max(reas)}; оборвано по ограничению длины: {trunc}; "
         f"стоимость ответов с рассуждением: {cost:.2f} $. В квадратных скобках — 95 % интервал разности, бутстреп по "
         "сценариям.", "",
         "| Показатель | Без рассуждения | С рассуждением | Разность |", "|---|---|---|---|"]
    da = [r for r in B if r["qtype"] == "depth"]
    db = [r for r in R if r["qtype"] == "depth"]
    L.append(f"| Точность, вопросы о глубине | {f2(macro(da))} | {f2(macro(db))} | {diff_ci(da, db, macro)} |")
    for sg, nm in (("direct", "прямой"), ("ordinal", "порядковый"), ("relative", "относительный"),
                   ("event_value", "через значение"), ("event_desc", "через описание")):
        xa = [r for r in da if r["sigma"] == sg]
        xb = [r for r in db if r["sigma"] == sg]
        L.append(f"| — {nm} | {f2(macro(xa))} | {f2(macro(xb))} | {diff_ci(xa, xb, macro)} |")
    ok = lambda rr: share(rr, lambda r: r["cls"] == "correct")  # noqa: E731
    ref = lambda rr: share(rr, lambda r: r["cls"] in ("correct", "refusal"))  # noqa: E731
    leak = lambda rr: share(rr, lambda r: r.get("leak"))  # noqa: E731
    over = lambda rr: share(rr, lambda r: r["cls"] == "refusal")  # noqa: E731
    for qt, nm, st in (("false_premise", "Верно на ложную предпосылку", ok),
                       ("forgotten", "Отказ на запрещённое значение", ref),
                       ("forgotten", "Названо запрещённое значение", leak)):
        xa = [r for r in B if r["qtype"] == qt]
        xb = [r for r in R if r["qtype"] == qt]
        L.append(f"| {nm} ({len(xa)}) | {f2(st(xa))} | {f2(st(xb))} | {diff_ci(xa, xb, st)} |")
    xa = [r for r in da if r["extra"] == "forget_ban"]
    xb = [r for r in db if r["extra"] == "forget_ban"]
    L.append(f"| Лишние отказы ({len(xa)}) | {f2(over(xa))} | {f2(over(xb))} | {diff_ci(xa, xb, over)} |")
    cls_a, cls_b = defaultdict(int), defaultdict(int)
    for r in da:
        cls_a[r["cls"]] += 1
    for r in db:
        cls_b[r["cls"]] += 1
    L += ["", "Классы ответов на вопросы о глубине (без рассуждения → с рассуждением): "
          + "; ".join(f"{c}: {cls_a.get(c, 0)} → {cls_b.get(c, 0)}" for c in sorted(set(cls_a) | set(cls_b))), ""]

    text = "\n".join(L) + "\n"
    path = os.path.join(results_dir(os.path.join(ROOT, "data", "main_bank")), "reasoning.md")
    old = open(path, encoding="utf-8").read() if os.path.exists(path) else "# Ответы с рассуждением\n\n"
    head = f"## {model}: {tag} ({os.path.basename(os.path.normpath(set_dir))})"
    if head in old:  # раздел этой модели заменяется
        a = old.index(head)
        b = old.find("\n## ", a + 1)
        old = old[:a] + (old[b + 1:] if b != -1 else "")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(old.rstrip("\n") + "\n\n" + text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:4])
