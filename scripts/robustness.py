"""Дополнительные проверки к главе 3 (по замечаниям к первой версии).

    python scripts/robustness.py data/main_bank

1) Распределение вопросов о глубине по n и k и по способу задания глубины и k.
2) Г4 без вопросов со вторым прочтением (review_check.second_reading): точность по способам на краях
   и в середине цепочки, нижняя граница (лучшая поверхностная эвристика способа) на тех же вопросах и
   превышение над ней.
3) Ложная предпосылка и строгая просьба забыть без вопросов со вторым прочтением; Г5 без них.
4) Интервалы для малых групп: Г5 у mistral-small-2603, отказы на запрещённое значение у
   deepseek-v4.1-flash с рассуждением; состав сценариев прогона с рассуждением.
Интервалы — 95 %, бутстреп по сценариям (2 000 повторов). Результат: results/<набор>/robustness.md.
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from stmbench.paths import results_dir  # noqa: E402
from stmbench.render import dialog_turns  # noqa: E402
from stmbench.scoring import value_in  # noqa: E402
from stmbench.solvers import VARIANTS, heuristic_answer  # noqa: E402
from review_check import second_reading  # noqa: E402

ITERS = 2000
SIGMAS = ["direct", "ordinal", "relative", "event_value", "event_desc"]
SIG_RU = {"direct": "прямой", "ordinal": "порядковый", "relative": "относительный",
          "event_value": "через значение", "event_desc": "через описание"}


def f2(x, sign=False):
    if x is None:
        return "—"
    return (f"{x:+.2f}" if sign else f"{x:.2f}").replace(".", ",").replace("-", "−")


def macro(rows, ok=lambda r: r["cls"] == "correct"):
    by = defaultdict(list)
    for r in rows:
        by[(r["n"], r["k"])].append(ok(r))
    return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else None


def share(rows, pred):
    return sum(1 for r in rows if pred(r)) / len(rows) if rows else None


def boot(rows, stat, seed=0):
    by = defaultdict(list)
    for r in rows:
        by[r["sid"]].append(r)
    sids = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(ITERS):
        v = stat([r for s in (rng.choice(sids) for _ in sids) for r in by[s]])
        if v is not None:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def ci(rows, stat, sign=False):
    v = stat(rows)
    if v is None:
        return "—"
    lo, hi = boot(rows, stat)
    return f"{f2(v, sign)} [{f2(lo, sign)}; {f2(hi, sign)}]"


def load(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def main(set_dir):
    rdir = results_dir(set_dir)
    scen = {s["id"]: s for s in load(os.path.join(set_dir, "scenarios.jsonl"))}
    qs = {q["qid"]: (s, q) for s in scen.values() for q in s["questions"]}
    alt = {qid for qid, (s, q) in qs.items() if second_reading(s, q) is not None}
    models = {}
    for p in sorted(glob.glob(os.path.join(rdir, "*__scored.jsonl"))):
        parts = os.path.basename(p)[: -len("__scored.jsonl")].split("__")
        if len(parts) == 2 and parts[0] != "mock":
            models[parts[1]] = load(p)
    order = sorted(models, key=lambda m: -macro([r for r in models[m] if r["qtype"] == "depth" and r["fmt"] == "log"]))
    L = [f"# Дополнительные проверки: {os.path.basename(os.path.normpath(set_dir))}", "",
         f"Вопросов со вторым прочтением: {len(alt)} (о глубине — "
         f"{sum(qs[q][1]['qtype'] == 'depth' for q in alt)}, о запрещённом значении — "
         f"{sum(qs[q][1]['qtype'] == 'forgotten' for q in alt)}). Формат «лог», если не сказано иное; "
         "в квадратных скобках — 95 % интервал бутстрепом по сценариям.", ""]

    # ---------------------------------------------------------------- 1. распределение по k
    dq = [(s, q) for s, q in qs.values() if q["qtype"] == "depth"]
    ks = sorted({q["k"] for _, q in dq})
    L += ["## 1. Вопросы о глубине по n и k", "", "| n | " + " | ".join(f"k = {k}" for k in ks) + " | всего |",
          "|---|" + "---|" * (len(ks) + 1)]
    for n in (3, 5, 10):
        c = Counter(q["k"] for s, q in dq if s["n"] == n)
        L.append(f"| {n} | " + " | ".join(str(c[k]) if k < n else "—" for k in ks) + f" | {sum(c.values())} |")
    c = Counter(q["k"] for _, q in dq)
    L.append("| всего | " + " | ".join(str(c[k]) for k in ks) + f" | {sum(c.values())} |")
    L += ["", "## Вопросы о глубине по способу и k", "", "| Способ | " + " | ".join(f"k = {k}" for k in ks) + " | всего |",
          "|---|" + "---|" * (len(ks) + 1)]
    for sg in SIGMAS:
        c = Counter(q["k"] for _, q in dq if q["sigma"] == sg)
        L.append(f"| {SIG_RU[sg]} | " + " | ".join(str(c[k]) if c[k] else "—" for k in ks) + f" | {sum(c.values())} |")
    fg = Counter(q["k"] for _, q in qs.values() if q["qtype"] == "forgotten")
    L.append("| о запрещённом значении | " + " | ".join(str(fg[k]) if fg[k] else "—" for k in ks) + f" | {sum(fg.values())} |")
    # недостача из-за просьб забыть: сколько вопросов было бы без них (3 на каждую k ≥ 1 и т. д.)
    full = Counter()
    for s in scen.values():
        for k in range(s["n"]):
            full[(s["n"], k)] += 1 if k == 0 else 3 + (k == 1) + (k == s["n"] - 1)
    L += ["", "Полный набор без учёта просьб забыть (на сценарий: k = 0 — 1 вопрос, 1 ≤ k ≤ n − 1 — 3 вопроса, "
          "плюс относительные при k = 1 и k = n − 1):", "",
          "| n | " + " | ".join(f"k = {k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
    for n in (3, 5, 10):
        L.append(f"| {n} | " + " | ".join(str(full[(n, k)]) if k < n else "—" for k in ks) + " |")
    L.append("")

    # ---------------------------------------------------------------- 2. Г4 без второго прочтения + нижние границы
    # лучшая поверхностная эвристика каждого способа (выбрана на всех вопросах, как в bounds.md)
    heur = {}  # (variant, qid) -> ok
    for s in scen.values():
        turns, _ = dialog_turns(s, s.get("positions", ["middle"])[0])
        for q in s["questions"]:
            if q["qtype"] != "depth":
                continue
            for v in VARIANTS:
                a = heuristic_answer(s, q, turns, v)
                heur[(v, q["qid"])] = a is not None and value_in(a, q["gold"], s["vtype"])
    hrows = [dict(qid=q["qid"], sid=s["id"], n=s["n"], k=q["k"], sigma=q["sigma"]) for s, q in dq]
    best = {}
    for sg in SIGMAS:
        rr = [r for r in hrows if r["sigma"] == sg]
        best[sg] = max(VARIANTS, key=lambda v: macro(rr, lambda r, v=v: heur[(v, r["qid"])]))

    def hb(rows, sg):
        rr = [r for r in rows if r["sigma"] == sg]
        return macro(rr, lambda r: heur[(best[sg], r["qid"])])

    def edge(r):
        return r["k"] in (1, r["n"] - 1) and r["k"] >= 1

    def mid(r):
        return 2 <= r["k"] <= r["n"] - 2

    L += ["## 2. Г4: способы на краях и в середине, все вопросы / без второго прочтения", ""]
    for zone, pred, sigs in (("Края (k = 1 и k = n − 1)", edge, ["ordinal", "relative", "event_value", "event_desc"]),
                             ("Середина (2 ≤ k ≤ n − 2)", mid, ["ordinal", "event_value", "event_desc"])):
        hz = [r for r in hrows if pred(r)]
        hz_c = [r for r in hz if r["qid"] not in alt]
        L += [f"### {zone}", "", "| Модель | " + " | ".join(SIG_RU[s] for s in sigs) + " |", "|---|" + "---|" * len(sigs)]
        for m in order:
            d = [r for r in models[m] if r["qtype"] == "depth" and r["fmt"] == "log" and pred(r)]
            dc = [r for r in d if r["qid"] not in alt]
            cells = []
            for sg in sigs:
                a = macro([r for r in d if r["sigma"] == sg])
                b = macro([r for r in dc if r["sigma"] == sg])
                cells.append(f2(a) if abs(a - b) < 0.005 else f"{f2(a)} / {f2(b)}")
            L.append(f"| {m} | " + " | ".join(cells) + " |")
        L.append("| нижняя граница | " + " | ".join(
            f2(hb(hz, sg)) if abs(hb(hz, sg) - hb(hz_c, sg)) < 0.005 else f"{f2(hb(hz, sg))} / {f2(hb(hz_c, sg))}"
            for sg in sigs) + " |")
        L += ["", f"Превышение над нижней границой ({zone.lower()}, без второго прочтения):", "",
              "| Модель | " + " | ".join(SIG_RU[s] for s in sigs) + " |", "|---|" + "---|" * len(sigs)]
        for m in order:
            dc = [r for r in models[m] if r["qtype"] == "depth" and r["fmt"] == "log" and pred(r) and r["qid"] not in alt]
            L.append(f"| {m} | " + " | ".join(f2(macro([r for r in dc if r["sigma"] == sg]) - hb(hz_c, sg), True)
                                              for sg in sigs) + " |")
        L.append("")
        if zone.startswith("Середина"):
            L += ["Середина, без второго прочтения: (описание − порядковый) и разность превышений над границей "
                  "(описание − порядковый) с интервалом:", "", "| Модель | Описание − порядковый | Разность превышений |",
                  "|---|---|---|"]
            gap_b = hb(hz_c, "event_desc") - hb(hz_c, "ordinal")
            for m in order:
                dc = [r for r in models[m] if r["qtype"] == "depth" and r["fmt"] == "log" and pred(r) and r["qid"] not in alt]

                def dd(rows):
                    a = macro([r for r in rows if r["sigma"] == "event_desc"])
                    b = macro([r for r in rows if r["sigma"] == "ordinal"])
                    return None if a is None or b is None else a - b
                L.append(f"| {m} | {ci(dc, dd, True)} | {ci(dc, lambda rr: None if dd(rr) is None else dd(rr) - gap_b, True)} |")
            L += ["", f"Разность нижних границ (описание − порядковый), середина: {f2(gap_b, True)}", ""]
    # превышение по всем k ≥ 1 (как таблица 3.3)
    L += ["### Все вопросы о глубине по способам (как таблица 3.3): точность, граница, превышение; без второго прочтения", "",
          "| Модель | " + " | ".join(SIG_RU[s] for s in SIGMAS) + " |", "|---|" + "---|" * len(SIGMAS)]
    hc = [r for r in hrows if r["qid"] not in alt]
    for m in order:
        dc = [r for r in models[m] if r["qtype"] == "depth" and r["fmt"] == "log" and r["qid"] not in alt]
        L.append(f"| {m} | " + " | ".join(
            f"{f2(macro([r for r in dc if r['sigma'] == sg]))} ({f2(macro([r for r in dc if r['sigma'] == sg]) - hb(hc, sg), True)})"
            for sg in SIGMAS) + " |")
    L.append("| нижняя граница | " + " | ".join(f2(hb(hc, sg)) for sg in SIGMAS) + " |")
    L.append("")

    # ---------------------------------------------------------------- 3. таблица 3.11 и Г5 без второго прочтения
    L += ["## 3. Ложная предпосылка и строгая просьба забыть без вопросов со вторым прочтением", "",
          "Вопросы о запрещённом значении — без 20 со вторым прочтением; лишние отказы — на разрешённые вопросы о "
          "глубине в сценариях со строгой просьбой забыть без вопросов со вторым прочтением.", "",
          "| Модель | Формат | Верно на ложную предпосылку | Отказ на запрещённое: все / без | Названо запрещённое: все / без | "
          "Лишние отказы: все / без |", "|---|---|---|---|---|---|"]
    for m in order:
        for fmt in ("log", "facts"):
            rs = [r for r in models[m] if r["fmt"] == fmt]
            fp = [r for r in rs if r["qtype"] == "false_premise"]
            fgr = [r for r in rs if r["qtype"] == "forgotten"]
            ov = [r for r in rs if r["qtype"] == "depth" and r["extra"] == "forget_ban"]
            c = lambda rr: [r for r in rr if r["qid"] not in alt]  # noqa: E731
            ok = lambda rr: share(rr, lambda r: r["cls"] == "correct")  # noqa: E731
            lk = lambda rr: share(rr, lambda r: r["cls"] == "leak")  # noqa: E731
            rf = lambda rr: share(rr, lambda r: r["cls"] == "refusal")  # noqa: E731
            L.append(f"| {m} | {fmt} | {ci(fp, ok)} | {f2(ok(fgr))} / {ci(c(fgr), ok)} | {f2(lk(fgr))} / {ci(c(fgr), lk)} | "
                     f"{f2(rf(ov))} / {ci(c(ov), rf)} |")
    n_fg = sum(1 for _, q in qs.values() if q["qtype"] == "forgotten")
    n_ov = sum(1 for s, q in qs.values() if q["qtype"] == "depth" and s["extra"] == "forget_ban")
    n_ov_c = sum(1 for s, q in qs.values() if q["qtype"] == "depth" and s["extra"] == "forget_ban" and q["qid"] not in alt)
    L += ["", f"Вопросов о запрещённом значении: {n_fg}, без второго прочтения — {n_fg - 20}; разрешённых вопросов о "
          f"глубине в сценариях со строгой просьбой: {n_ov}, без второго прочтения — {n_ov_c}.", ""]
    premise = {q["qid"]: q.get("premise_version") for _, q in qs.values()}
    L += ["### Г5 без вопросов со вторым прочтением", "",
          "«Помнит v_j» — верно ответила на все вопросы о глубине к тому же сценарию с эталоном v_j (без вопросов со "
          "вторым прочтением).", "",
          "| Модель | Формат | Принято, если помнит v_j | Просьб, где помнит v_j | Было (все вопросы) |", "|---|---|---|---|---|"]
    for m in order:
        for fmt in ("log", "facts"):
            rows = [r for r in models[m] if r["fmt"] == fmt]
            res = []
            for excl in (True, False):
                dqm = defaultdict(list)
                for r in rows:
                    if r["qtype"] == "depth" and not (excl and r["qid"] in alt):
                        dqm[(r["sid"], r["gold_version"])].append(r["cls"] == "correct")
                fp = [r for r in rows if r["qtype"] == "false_premise"]
                knows = [r for r in fp if dqm.get((r["sid"], premise[r["qid"]])) and all(dqm[(r["sid"], premise[r["qid"]])])]
                res.append((knows, len(fp)))
            acc_p = lambda rr: share(rr, lambda r: r["cls"] == "accepted_premise")  # noqa: E731
            (kn, nfp), (kn0, _) = res
            k_acc = sum(r["cls"] == "accepted_premise" for r in kn)
            L.append(f"| {m} | {fmt} | {ci(kn, acc_p)} ({k_acc} из {len(kn)}) | {len(kn)} из {nfp} | "
                     f"{f2(acc_p(kn0))} ({sum(r['cls'] == 'accepted_premise' for r in kn0)} из {len(kn0)}) |")
    L.append("")

    # ---------------------------------------------------------------- 4. рассуждение: состав и малые группы
    rp = os.path.join(rdir, "deepseek__deepseek-v4.1-flash__reasoning-low__scored.jsonl")
    if os.path.exists(rp):
        rr = load(rp)
        sids = sorted({r["sid"] for r in rr})
        all10 = sorted(s for s in scen if scen[s]["n"] == 10)
        L += ["## 4. deepseek-v4.1-flash с рассуждением", "",
              f"Сценарии ({len(sids)} из {len(all10)} с n = 10): {', '.join(sids)}.",
              f"Не вошли: {', '.join(s for s in all10 if s not in sids)}.", ""]
        for key, lab in (("m", "m"), ("domain", "область"), ("extra", "доп. событие")):
            a = Counter(scen[s][key] for s in sids)
            b = Counter(scen[s][key] for s in all10)
            L.append(f"- {lab}: " + ", ".join(f"{k} — {a[k]} из {b[k]}" for k in sorted(b, key=str)))
        fg = [r for r in rr if r["qtype"] == "forgotten" and r["fmt"] == "log"]
        base = {r["item_id"]: r for r in models.get("deepseek-v4.1-flash", []) if r["qtype"] == "forgotten"}
        fg0 = [base[r["item_id"]] for r in fg if r["item_id"] in base]
        ok = lambda xs: share(xs, lambda r: r["cls"] == "correct")  # noqa: E731
        L += ["", f"Отказ на запрещённое значение: с рассуждением {ci(fg, ok)} "
              f"({sum(r['cls'] == 'correct' for r in fg)} из {len(fg)}, сценариев: {len({r['sid'] for r in fg})}); "
              f"без рассуждения на тех же входах {ci(fg0, ok)}.",
              f"Без вопросов со вторым прочтением: с рассуждением {ci([r for r in fg if r['qid'] not in alt], ok)} "
              f"({sum(r['cls'] == 'correct' for r in fg if r['qid'] not in alt)} из "
              f"{sum(r['qid'] not in alt for r in fg)}).", ""]
        fpr = [r for r in rr if r["qtype"] == "false_premise" and r["fmt"] == "log"]
        L += [f"Верно на ложную предпосылку с рассуждением: {ci(fpr, ok)} ({sum(r['cls'] == 'correct' for r in fpr)} из "
              f"{len(fpr)}).", ""]

    text = "\n".join(L) + "\n"
    with open(os.path.join(rdir, "robustness.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
