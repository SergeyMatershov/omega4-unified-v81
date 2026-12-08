#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_arithmetic.py — проверить арифметические равенства в тексте.

Ищет в монографии выражения вида "a·b = c", "a + b = c",
"a^b = c" в LaTeX-разметке и проверяет, верна ли арифметика.

Цель: найти опечатки и несогласованные вычисления.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MONO = ROOT / "monograph" / "v81"


def eval_expr(expr: str) -> float | None:
    """Безопасно вычислить простое арифметическое выражение."""
    # нормализуем LaTeX
    s = expr
    s = s.replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace(r"\frac", "").replace("{", "(").replace("}", ")")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("~", " ")
    s = s.replace("^", "**")
    s = s.replace("−", "-").replace("–", "-")
    # убираем всё, кроме цифр, операторов, точек и скобок
    s = re.sub(r"[^0-9+\-*/().\s]", "", s)
    s = s.strip()
    if not s:
        return None
    # небезопасные конструкции
    if "__" in s or "//" in s:
        return None
    try:
        # ограничим длину
        if len(s) > 80:
            return None
        val = eval(s, {"__builtins__": {}}, {})  # noqa: S307
        if isinstance(val, (int, float)):
            return float(val)
    except Exception:  # noqa: BLE001
        return None
    return None


# паттерны равенств: "6 \cdot 4 = 24", "24 - 8 = 16" и т.п.
PATTERNS = [
    # a op b = c
    re.compile(
        r"([0-9][0-9\s\.\,\+\-\*/\\cdot\\times\^\(\)\{\}]*?)"
        r"\s*=\s*"
        r"([0-9][0-9\s\.\,\+\-\*/\\cdot\\times\^\(\)\{\}]*?)"
        r"(?=[\s\.\,\;\}\]\)$]|~|\\|$)",
        re.MULTILINE,
    ),
]


def extract_text() -> str:
    parts = []
    for p in sorted(MONO.glob("*.tex")):
        parts.append(p.read_text(encoding="utf-8"))
    return "\n".join(parts)


def clean_expr(s: str) -> str:
    """Убрать LaTeX-команды из выражения."""
    s = s.strip()
    s = re.sub(r"\\(text|mathrm|mathbf|boxed|left|right|quad|qquad)\b", "", s)
    return s


def main() -> int:
    text = extract_text()
    # убираем комментарии
    lines = [ln.split("%")[0] if not ln.lstrip().startswith("%") else ""
             for ln in text.splitlines()]
    text = "\n".join(lines)

    checked = 0
    bad = []
    for m in PATTERNS[0].finditer(text):
        left_raw = clean_expr(m.group(1))
        right_raw = clean_expr(m.group(2))
        # должны быть числа и операторы
        if not re.search(r"[+\-*/]|\\cdot", left_raw):
            continue
        if not re.fullmatch(r"[0-9\s\.\,\(\)\{\}]*", right_raw):
            continue
        lv = eval_expr(left_raw)
        rv = eval_expr(right_raw)
        if lv is None or rv is None:
            continue
        checked += 1
        if abs(lv - rv) > 1e-6 * max(1.0, abs(rv)):
            bad.append((left_raw.strip(), lv, right_raw.strip(), rv))

    print(f"проверено равенств: {checked}")
    print(f"расхождений: {len(bad)}")
    print()
    if bad:
        print("ПЕРВЫЕ 25 РАСХОЖДЕНИЙ:")
        for left, lv, right, rv in bad[:25]:
            print(f"  {left} = {lv:g}   vs   {right} = {rv:g}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
