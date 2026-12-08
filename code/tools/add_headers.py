#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_headers.py — единый заголовок с ORCID и лицензией во все файлы v81.

ЧТО ДЕЛАЕТ.
Для каждого Python-файла v81 (omega4/, tools/, tests/, main.py, start.py)
добавляет в конец модульного docstring блок:

    Автор:     Сергей Викторович Матершов
    ORCID:     0009-0009-0641-1357
    Лицензия:  CC BY-NC-ND 4.0
    Проект:    Ω⁴-UNIFIED, модель v81
    Дата:      2026-11-20

Если блок уже есть — не дублирует (проверяет по «ORCID:»).

ЗАЧЕМ. Перед статьёй и продакшном каждый файл должен нести сведения
об авторе и лицензии — это требование к опубликованному коду.

Запуск:
    python tools/add_headers.py            # применить
    python tools/add_headers.py --check    # только показать, где нет блока
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

HEADER = """
Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""

# файлы, которые не трогаем: чужие модули и автогенерируемые
EXCLUDE_DIRS = {"model80", "upstream", "__pycache__", "reference", "data"}
EXCLUDE_FILES = {"main_log.py"}


def iter_targets() -> list[Path]:
    out = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if p.name in EXCLUDE_FILES:
            continue
        out.append(p)
    return sorted(out)


def find_docstring_span(src: str) -> tuple[int, int] | None:
    """Вернуть (start, end) позиции модульного docstring в тексте."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    if not tree.body:
        return None
    node = tree.body[0]
    if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)):
        return None
    # позиции в символах: берём от начала строки node до конца
    start = node.lineno - 1
    end = node.end_lineno          # 1-based, включительно → индекс после
    lines = src.splitlines(keepends=True)
    return start, end


def has_orcid(src: str) -> bool:
    return "ORCID:" in src[:4000]


def process(path: Path, check_only: bool = False) -> str:
    """Обработать один файл. Возвращает статус."""
    src = path.read_text(encoding="utf-8")
    if has_orcid(src):
        return "уже есть"

    span = find_docstring_span(src)
    if span is None:
        return "НЕТ docstring — пропущен"

    start, end = span
    lines = src.splitlines(keepends=True)
    doc_lines = lines[start:end]

    # находим строку с закрывающими кавычками (последняя в docstring)
    close_idx = None
    for i in range(len(doc_lines) - 1, -1, -1):
        if '"""' in doc_lines[i] or "'''" in doc_lines[i]:
            close_idx = i
            break
    if close_idx is None:
        return "не найдены закрывающие кавычки"

    if check_only:
        return "НЕТ блока"

    # вставляем HEADER перед закрывающими кавычками
    close_line = doc_lines[close_idx]
    q = '"""' if '"""' in close_line else "'''"
    before = close_line[: close_line.rfind(q)]
    after = close_line[close_line.rfind(q):]
    # если docstring в одну строку — переформатируем
    if close_idx == 0:
        content = before.replace(q, "", 1).strip()
        new_doc = [f'{q}{content}\n', HEADER, f'{q}\n']
        # сохраняем отступы, если многострочный стиль
        if "\n" in src[:0]:
            pass
        doc_lines = new_doc
    else:
        doc_lines[close_idx] = before.rstrip() + "\n" + HEADER + after

    new_lines = lines[:start] + doc_lines + lines[end:]
    new_src = "".join(new_lines)

    # проверяем, что синтаксис не сломался
    try:
        ast.parse(new_src)
    except SyntaxError as e:
        return f"ОШИБКА синтаксиса после вставки: {e}"

    path.write_text(new_src, encoding="utf-8")
    return "добавлено"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="только проверить")
    args = ap.parse_args()

    targets = iter_targets()
    print(f"файлов к обработке: {len(targets)}\n")
    stats = {}
    for p in targets:
        try:
            status = process(p, check_only=args.check)
        except Exception as e:  # noqa: BLE001
            status = f"ОШИБКА: {type(e).__name__}: {e}"
        rel = p.relative_to(ROOT)
        stats[status] = stats.get(status, 0) + 1
        if status not in ("уже есть", "добавлено"):
            print(f"  {rel}: {status}")
        elif status == "добавлено":
            print(f"  {rel}: + заголовок")

    print("\nитог:")
    for k, v in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
