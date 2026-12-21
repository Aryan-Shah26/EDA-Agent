"""
Answer verifier: flags numbers in the agent's final answer that no source from
the same turn supports, so an invented figure can't pass as a finding.

Sources are the turn's tool outputs, plus anything else the model legitimately
saw (the question, the dataset profile). Matching follows the answer's own
rounding: "8.2%" is supported by 0.0823, "1,204" by 1204.0.
"""
import math
import re

# A number not glued to a word or another number, so `C06`, `col_179`, `PROMO00`,
# `x2` and dates' inner parts stay out. Group 1 is the number itself.
NUMBER = re.compile(r"(?<![\w.])(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?)(?![\w])")
LIST_MARKER = re.compile(r"^\s*(\d+)[.)]\s", re.MULTILINE)
# Integers this small are almost always counting words ("top 3", "2 columns"); flagging them is noise.
TRIVIAL_MAX = 10


def _numbers(text: str) -> list[tuple[str, float]]:
    """(as written, value) for each number in `text`, list markers left out."""
    markers = {m.start(1) for m in LIST_MARKER.finditer(text)}
    out = []
    for m in NUMBER.finditer(text):
        if m.start(1) in markers:
            continue
        raw = m.group(1)
        try:
            out.append((raw, float(raw.replace(",", ""))))
        except ValueError:
            pass
    return out


def _decimals(raw: str) -> int:
    if "e" in raw.lower():
        return 12
    return len(raw.split(".")[1]) if "." in raw else 0


def _supported(raw: str, value: float, sources: list[float]) -> bool:
    half_step = 0.5 * 10 ** -_decimals(raw) + 1e-9
    for s in sources:
        for scaled in (s, s * 100, s / 100):  # 0.082 <-> 8.2%, and the reverse
            if abs(scaled - value) <= half_step:
                return True
    return False


def unsupported_numbers(answer: str, tool_outputs: list[str]) -> list[str]:
    """Returns the numbers (as written in `answer`) that match nothing in `tool_outputs`.

    Pass every text the model was allowed to take numbers from: tool results of the
    turn, the user's question, the dataset profile."""
    sources = [v for text in tool_outputs for _, v in _numbers(text)]
    flagged = []
    for raw, value in _numbers(answer):
        if value.is_integer() and abs(value) <= TRIVIAL_MAX and _decimals(raw) == 0:
            continue
        if math.isfinite(value) and not _supported(raw, value, sources):
            flagged.append(raw)
    return flagged
