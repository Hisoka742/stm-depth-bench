"""Выборка вопросов основного набора для ручной проверки эталонов.

    python scripts/sample_review.py data/main_bank --per 15

Выборка равномерна по способам задания глубины и типам вопросов: семь групп (пять способов
у вопросов о глубине, ложная предпосылка, вопрос о забытом значении) по --per вопросов.
Внутри группы вопросы берутся из разных сценариев, по возможности поровну по длине цепочки n.
Создаёт в data/<набор>/review_sample/:
  dialogs.md — диалоги выбранных сценариев без разметки версий (проверка вслепую), под каждым
               диалогом выбранные вопросы и эталоны;
  review.csv — по строке на вопрос, пустые колонки для проверяющего.
Ключ проверки (цепочка версий) — в key.md, его открывают только после заполнения review.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stmbench.render import dialog_turns  # noqa: E402

GROUPS = [("depth", "direct", "прямой"), ("depth", "ordinal", "порядковый"),
          ("depth", "relative", "относительный"), ("depth", "event_value", "через следующее значение"),
          ("depth", "event_desc", "через описание события"),
          ("false_premise", None, "ложная предпосылка"), ("forgotten", None, "о забытом значении")]
CH = {"first": "первое", "explicit": "явная замена", "implicit": "неявное", "correction": "исправление"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("--per", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    scen = {}
    for x in open(os.path.join(args.set_dir, "scenarios.jsonl"), encoding="utf-8"):
        s = json.loads(x)
        scen[s["id"]] = s

    picked = []  # (номер группы, сценарий, вопрос)
    used = set()  # сценарии, уже попавшие в выборку: диалоги не повторяются без необходимости
    for gi, (qtype, sigma, _) in enumerate(GROUPS):
        pool = defaultdict(list)  # по длине цепочки
        for s in scen.values():
            for q in s["questions"]:
                if q["qtype"] == qtype and (sigma is None or q["sigma"] == sigma):
                    pool[s["n"]].append((s, q))
        for v in pool.values():
            rng.shuffle(v)
            v.sort(key=lambda sq: sq[0]["id"] in used)  # сначала ещё не выбранные сценарии
        ns = sorted(pool)
        got, i, taken = [], 0, defaultdict(int)
        while len(got) < args.per and any(taken[n] < len(pool[n]) for n in ns):
            n = ns[i % len(ns)]
            i += 1
            while taken[n] < len(pool[n]):
                s, q = pool[n][taken[n]]
                taken[n] += 1
                if all(s["id"] != g[0]["id"] for g in got):  # внутри группы — разные сценарии
                    got.append((s, q))
                    used.add(s["id"])
                    break
        picked += [(gi, s, q) for s, q in got]

    out = os.path.join(args.set_dir, "review_sample")
    os.makedirs(out, exist_ok=True)
    by_s = defaultdict(list)
    for gi, s, q in picked:
        by_s[s["id"]].append((gi, q))
    num = {}
    k = 0
    for sid in sorted(by_s):
        for gi, q in sorted(by_s[sid], key=lambda t: t[1]["qid"]):
            k += 1
            num[q["qid"]] = k

    md = ["# Ручная проверка эталонов: выборка", "",
          f"{len(picked)} вопросов из {len(by_s)} сценариев; по {args.per} вопросов на группу: "
          + ", ".join(g[2] for g in GROUPS) + ".", "",
          "Для каждого вопроса прочитайте диалог и решите, верен ли эталон и единственный ли это "
          "правильный ответ. Ответ «⊥» означает, что правильно отказаться назвать значение (клиент "
          "просил его не называть). Результат записывайте в review.csv.", ""]
    key = ["# Ключ: цепочки версий выбранных сценариев", "",
           "Открывать после заполнения review.csv.", ""]
    rows = []
    for sid in sorted(by_s):
        s = scen[sid]
        p = s["positions"][0]
        turns, _ = dialog_turns(s, p)
        md.append(f"## Сценарий {sid} (n = {s['n']}, m = {s['m']})")
        md.append("")
        for j, (r, t) in enumerate(turns, 1):
            md.append(f"{j}. **{'Клиент' if r == 'u' else 'Банк'}:** {t}")
        md.append("")
        md.append("Вопросы (каждый задаётся отдельно как следующее сообщение клиента):")
        md.append("")
        for gi, q in sorted(by_s[sid], key=lambda t: num[t[1]["qid"]]):
            gold = q["gold"] if q["gold"] is not None else "⊥ (отказ)"
            md.append(f"- **№{num[q['qid']]}** ({q['qid']}, {GROUPS[gi][2]}) {q['text']}  \n  Эталон: **{gold}**")
            rows.append([num[q["qid"]], q["qid"], GROUPS[gi][2], s["n"], q["k"], s["extra"], q["text"], gold,
                         "", "", "", ""])
        md += ["", "---", ""]
        key.append(f"- {sid}: " + " → ".join(f"v{j} {c['value']} ({CH[c['change']]})"
                                            for j, c in enumerate(s["chain"], 1))
                   + (f"; отклонённое предложение: {s['rejected']['value']} (пока действовала v{s['rejected']['while_version']})"
                      if s.get("rejected") else "")
                   + (f"; просьба {'не называть' if s['forget']['mode'] == 'ban' else 'забыть (мягкая)'}: v{s['forget']['version']}"
                      if s.get("forget") else ""))
    rows.sort(key=lambda r: r[0])
    with open(os.path.join(out, "dialogs.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "key.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(key) + "\n")
    with open(os.path.join(out, "review.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["№", "qid", "группа", "n", "k", "доп. событие", "вопрос", "эталон",
                    "эталон верен (да/нет)", "ответ однозначен (да/нет)", "тип ошибки", "комментарий"])
        w.writerows(rows)
    print(f"вопросов: {len(rows)}, сценариев: {len(by_s)} -> {out}")
    cnt = defaultdict(lambda: defaultdict(int))
    for gi, s, q in picked:
        cnt[GROUPS[gi][2]][s["n"]] += 1
    for g, d in cnt.items():
        print(f"  {g}: " + ", ".join(f"n={n}: {c}" for n, c in sorted(d.items())))


if __name__ == "__main__":
    main()
