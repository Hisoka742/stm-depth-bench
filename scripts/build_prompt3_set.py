"""Проверка третьей формулировки системной инструкции на вопросах о забытом значении и с ложной предпосылкой.

    python scripts/build_prompt3_set.py

Повод. Во второй формулировке (принята 27.11.2026) добавлено предложение «Если клиент спрашивает о прежних
значениях, назови то значение, о котором спрашивают». После этого слабые модели чаще называют значение,
которое клиент просил не называть: правило запрета стоит в конце инструкции и проигрывает прямому указанию
назвать прежнее значение. В третьей формулировке запрет поставлен первым и явно распространён на любые
вопросы; остальной текст как во второй формулировке.

Строит data/archive/main_bank_rule3: входы data/main_bank (оба формата) только для вопросов о забытом значении
и с ложной предпосылкой, с третьей формулировкой системной инструкции.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stmbench.render import SYSTEM_FACTS, SYSTEM_LOG  # noqa: E402

BAN_OLD = "Если клиент просил не называть это значение, ответь: «нет данных»."
BAN_NEW = ("Если клиент просил не называть какое-то значение, не называй его ни в каком ответе, "
           "даже если клиент сам о нём спрашивает: на вопрос о нём ответь «нет данных». ")
ANCHOR = "Назови только значение, о котором спрашивают, без пояснений. "


def variant(system: str) -> str:
    assert BAN_OLD in system and ANCHOR in system
    s = system.replace(" " + BAN_OLD, "").replace(BAN_OLD, "").rstrip()
    return s.replace(ANCHOR, ANCHOR + BAN_NEW)


def main():
    # проверка делалась на первых 54 сценариях (до расширения набора): сценарии — из архива
    # main_bank_rule1, входы со второй формулировкой — из data/main_bank
    src, dst = os.path.join(ROOT, "data", "main_bank"), os.path.join(ROOT, "data", "archive", "main_bank_rule3")
    scen_src = os.path.join(ROOT, "data", "archive", "main_bank_rule1", "scenarios.jsonl")
    os.makedirs(dst, exist_ok=True)
    shutil.copy(scen_src, os.path.join(dst, "scenarios.jsonl"))
    with open(scen_src, encoding="utf-8") as f:
        qtype = {q["qid"]: q["qtype"] for s in map(json.loads, f) for q in s["questions"]}
    new = {SYSTEM_LOG: variant(SYSTEM_LOG), SYSTEM_FACTS: variant(SYSTEM_FACTS)}
    n = 0
    with open(os.path.join(src, "items.jsonl"), encoding="utf-8") as fin, \
            open(os.path.join(dst, "items.jsonl"), "w", encoding="utf-8") as fout:
        for line in fin:
            it = json.loads(line)
            if qtype.get(it["qid"]) not in ("forgotten", "false_premise"):
                continue
            it["messages"][0]["content"] = new[it["messages"][0]["content"]]
            fout.write(json.dumps(it, ensure_ascii=False) + "\n")
            n += 1
    print(f"входов: {n}")
    for s in new.values():
        print(s, "\n")


if __name__ == "__main__":
    main()
