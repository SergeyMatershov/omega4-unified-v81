#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fix_genome_strings.py — починить оборванные строки в constants_genome_omega4.py.

ПРОБЛЕМА.
Файл генерировался автоматически, и в нём есть многострочные значения,
записанные как обычные строки в одинарных кавычках:
    'value': 'c₂ = ... → эффекта:
      1. ...
      СТАТУС: ...',
Python считает это незакрытой строкой — файл не компилируется.

РЕШЕНИЕ.
Находим каждую пару «открывающая одинарная кавычка → перевод строки»,
ищем закрывающую кавычку на одной из следующих строк и заменяем
одиночные кавычки на тройные.

Алгоритм итеративный: чиним одну ошибку, пробуем ast.parse снова,
пока файл не станет валидным (или пока не исчерпаем попытки).

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

TARGET = (Path(__file__).resolve().parent.parent
          / "model80" / "constants_genome_omega4.py")

MAX_ITER = 500


def find_error(text: str) -> int | None:
    """Номер строки (1-based) с unterminated string literal, или None."""
    try:
        ast.parse(text)
        return None
    except SyntaxError as e:
        if "unterminated string literal" in str(e):
            return e.lineno
        return None


def fix_one(lines: list[str], ln: int) -> bool:
    """Починить одну оборванную строку, начинающуюся на строке ln (1-based).

    Возвращает True, если что-то изменилось.
    """
    i = ln - 1
    if i < 0 or i >= len(lines):
        return False

    line = lines[i]
    # Строка должна содержать открывающую кавычку и не иметь закрывающей
    # Ищем: 'value': 'ТЕКСТ  (одинарная кавычка, конец строки)
    m = re.search(r"(:\s*)'([^']*)$", line)
    if not m:
        return False

    prefix = line[:m.start()]
    first_chunk = m.group(2)

    # Ищем закрывающую кавычку на следующих строках
    # (строка, оканчивающаяся на ',)
    for j in range(i + 1, min(i + 60, len(lines))):
        if re.search(r"'[,)]\s*$", lines[j]):
            # Собираем многострочный текст
            body = [first_chunk] + lines[i + 1:j]
            # последняя строка: убираем завершающую кавычку
            last = re.sub(r"'([,)])\s*$", r"\1", lines[j])
            body.append(last)

            new_line = prefix + "'''" + body[0]
            lines[i] = new_line
            for k, chunk in enumerate(body[1:], start=i + 1):
                lines[k] = chunk
            # закрываем тройной кавычкой на последней строке
            lines[j] = re.sub(r"([,)])\s*$", r"'''\1", lines[j])
            return True

    return False


def main() -> int:
    text = TARGET.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)

    fixed = 0
    for _ in range(MAX_ITER):
        ln = find_error("".join(lines))
        if ln is None:
            break
        if not fix_one(lines, ln):
            print(f"  не удалось починить строку {ln}")
            break
        fixed += 1

    changed = "".join(lines)
    TARGET.write_text(changed, encoding="utf-8")

    # финальная проверка
    try:
        ast.parse(changed)
        print(f"  исправлено мест: {fixed}")
        print("  ✓ синтаксис валиден")
        return 0
    except SyntaxError as e:
        print(f"  исправлено мест: {fixed}")
        print(f"  ✗ ОСТАЛАСЬ ОШИБКА: строка {e.lineno}: {e.msg}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
