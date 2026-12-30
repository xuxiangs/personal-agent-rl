from __future__ import annotations

import json
import math
import re

_CJK = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def estimate_tokens(text) -> int:
    if not text:
        return 0
    text = str(text)
    cjk = len(_CJK.findall(text))
    return cjk + math.ceil((len(text) - cjk) / 4)


def extract_json(text) -> dict | None:
    if not text:
        return None
    text = _THINK.sub("", str(text)).strip()
    decoder = json.JSONDecoder()
    final, i = None, 0
    while i < len(text):
        if text[i] not in '{["':
            i += 1
            continue
        try:
            obj, end = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            i += 1
            continue
        if isinstance(obj, dict):
            final = obj
        i = end
    return final
