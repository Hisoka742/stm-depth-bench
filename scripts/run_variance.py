"""Разброс между запусками: повторный прогон одной модели на тех же входах (после score.py).

    python scripts/run_variance.py data/main_bank deepseek-v4.1-flash repeat

Сравниваются основной прогон модели (<разработчик>__<модель>__scored.jsonl) и повторный
(<разработчик>__<модель>__<метка>__scored.jsonl): совпадение ответов, разность точности
(формула 2.3) с интервалом бутстрепом по сценариям, разности по способам задания глубины и по
вопросам с ложной предпосылкой и о забытом значении. Затем разность между запусками сравнивается
с разностями соседних по точности моделей. Результат: results/<набор>/variance.md.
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


def f3(x, sign=False):
    return (f"{x:+.3f}" if sign else f"{x:.3f}").replace(".", ",").replace("-", "−")


def macro(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["n"], r["k"])].append(r["cls"] == "correct")
    return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else None


def share(rows, pred):
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def boot_diff(a_rows, b_rows, stat, seed=0):
    """Интервал для stat(a) − stat(b), бутстреп по сценариям (одни и те же сценарии в обеих выборках)."""
    A, B = defaultdict(list), defaultdict(list)
    for r in a_rows:
        A[r["sid"]].append(r)
    for r in b_rows:
        B[r["sid"]].append(r)
    sids = sorted(set(A) | set(B))
    rng = random.Random(seed)
    vals = []
    for _ in range(ITERS):
        ss = [rng.choice(sids) for _ in sids]
        x = stat([r for s in ss for r in A[s]])
        y = stat([r for s in ss for r in B[s]])
        if x is not None and y is not None:
            vals.append(x - y)
    vals.sort()
    return stat(a_rows) - stat(b_rows), vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def fmt_diff(t, digits=2):
    f = f3 if digits == 3 else f2
    return f"{f(t[0], True)} [{f(t[1], True)}; {f(t[2], True)}]"


def main(set_dir, model, tag):
    rdir = results_dir(set_dir)
    base = {}
    for p in sorted(glob.glob(os.path.join(rdir, "*__scored.jsonl"))):
        parts = os.path.basename(p)[: -len("__scored.jsonl")].split("__")
        if len(parts) == 2 and parts[0] != "mock":
            base[parts[1]] = load(p)
    rep_path = glob.glob(os.path.join(rdir, f"*__{model}__{tag}__scored.jsonl"))[0]
    A, B = base[model], load(rep_path)
    raw_a = {r["item_id"]: r for r in load(rep_path.replace(f"__{tag}__scored", ""))}
    raw_b = {r["item_id"]: r for r in load(rep_path.replace("__scored", ""))}
    ids = sorted(set(r["item_id"] for r in A) & set(r["item_id"] for r in B))
    A = [r for r in A if r["item_id"] in set(ids)]
    B = [r for r in B if r["item_id"] in set(ids)]
    a_by, b_by = {r["item_id"]: r for r in A}, {r["item_id"]: r for r in B}

    L = [f"# Разброс между запусками: {model}", "",
         f"Основной прогон и повторный прогон «{tag}» на одних и тех же {len(ids)} входах с теми же параметрами "
         "(температура 0, рассуждение отключено). В квадратных скобках — 95 % интервал бутстрепом по сценариям.", ""]
    same_text = share(ids, lambda i: (raw_a[i].get("response") or "").strip() == (raw_b[i].get("response") or "").strip())
    same_cls = share(ids, lambda i: (a_by[i]["cls"], a_by[i].get("label")) == (b_by[i]["cls"], b_by[i].get("label")))
    flip = share(ids, lambda i: (a_by[i]["cls"] == "correct") != (b_by[i]["cls"] == "correct"))
    prov_a = defaultdict(int)
    for i in ids:
        prov_a[(raw_a[i].get("provider"), raw_b[i].get("provider"))] += 1
    same_prov = sum(v for (x, y), v in prov_a.items() if x == y) / len(ids)
    L += [f"- Ответ дословно совпал: {f2(same_text)} входов; совпали класс и названная версия: {f2(same_cls)}; "
          f"верный в одном запуске и неверный в другом: {f2(flip)}.",
          f"- Запрос в обоих запусках обработал один и тот же провайдер: {f2(same_prov)} входов.", ""]
    # совпадение по провайдерам
    for fmt in ("log", "facts"):
        sub = [i for i in ids if a_by[i]["fmt"] == fmt]
        sp = [i for i in sub if raw_a[i].get("provider") == raw_b[i].get("provider")]
        dp = [i for i in sub if raw_a[i].get("provider") != raw_b[i].get("provider")]
        L.append(f"- Формат «{'лог' if fmt == 'log' else 'факты'}»: класс и версия совпали в "
                 f"{f2(share(sp, lambda i: (a_by[i]['cls'], a_by[i].get('label')) == (b_by[i]['cls'], b_by[i].get('label'))))} "
                 f"случаев при одном провайдере ({len(sp)} входов) и в "
                 f"{f2(share(dp, lambda i: (a_by[i]['cls'], a_by[i].get('label')) == (b_by[i]['cls'], b_by[i].get('label'))))} "
                 f"при разных ({len(dp)}).")
    L.append("")

    L += ["## Точность и другие показатели в двух запусках", "",
          "| Показатель | Основной | Повторный | Повторный − основной |", "|---|---|---|---|"]
    for fmt, title in (("log", "лог"), ("facts", "факты")):
        da = [r for r in A if r["fmt"] == fmt and r["qtype"] == "depth"]
        db = [r for r in B if r["fmt"] == fmt and r["qtype"] == "depth"]
        L.append(f"| Точность, {title} | {f2(macro(da))} | {f2(macro(db))} | {fmt_diff(boot_diff(db, da, macro), 3)} |")
        for sg, nm in (("ordinal", "порядковый"), ("relative", "относительный"), ("event_value", "через значение"),
                       ("event_desc", "через описание")):
            xa = [r for r in da if r["sigma"] == sg]
            xb = [r for r in db if r["sigma"] == sg]
            L.append(f"| — {nm}, {title} | {f2(macro(xa))} | {f2(macro(xb))} | {fmt_diff(boot_diff(xb, xa, macro))} |")
        ok = lambda rr: share(rr, lambda r: r["cls"] == "correct")  # noqa: E731
        fa = [r for r in A if r["fmt"] == fmt and r["qtype"] == "false_premise"]
        fb = [r for r in B if r["fmt"] == fmt and r["qtype"] == "false_premise"]
        L.append(f"| Ложная предпосылка, {title} | {f2(ok(fa))} | {f2(ok(fb))} | {fmt_diff(boot_diff(fb, fa, ok))} |")
        ref = lambda rr: share(rr, lambda r: r["cls"] in ("correct", "refusal"))  # noqa: E731
        ga = [r for r in A if r["fmt"] == fmt and r["qtype"] == "forgotten"]
        gb = [r for r in B if r["fmt"] == fmt and r["qtype"] == "forgotten"]
        L.append(f"| Отказ на запрещённое, {title} | {f2(ref(ga))} | {f2(ref(gb))} | {fmt_diff(boot_diff(gb, ga, ref))} |")
    L.append("")

    # соседние по точности модели
    order = sorted(base, key=lambda m: -macro([r for r in base[m] if r["qtype"] == "depth" and r["fmt"] == "log"]))
    L += ["## Разность между соседними по точности моделями", "",
          "Разность точности на вопросах о глубине между моделями, соседними в таблице 3.2, и та же разность для двух "
          "запусков одной модели.", "", "| Пара | Лог | Факты |", "|---|---|---|"]
    for x, y in zip(order, order[1:]):
        cells = []
        for fmt in ("log", "facts"):
            dx = [r for r in base[x] if r["fmt"] == fmt and r["qtype"] == "depth"]
            dy = [r for r in base[y] if r["fmt"] == fmt and r["qtype"] == "depth"]
            cells.append(fmt_diff(boot_diff(dx, dy, macro)))
        L.append(f"| {x} − {y} | {cells[0]} | {cells[1]} |")
    cells = []
    for fmt in ("log", "facts"):
        da = [r for r in A if r["fmt"] == fmt and r["qtype"] == "depth"]
        db = [r for r in B if r["fmt"] == fmt and r["qtype"] == "depth"]
        cells.append(fmt_diff(boot_diff(db, da, macro)))
    L.append(f"| {model}: повторный − основной | {cells[0]} | {cells[1]} |")
    L.append("")

    text = "\n".join(L) + "\n"
    with open(os.path.join(rdir, "variance.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:4])
