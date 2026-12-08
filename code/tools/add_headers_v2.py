#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_headers_v2.py — добавить недостающие шапки в Python-файлы модели.

ЧТО ДЕЛАЕТ.
Для файлов без модульного docstring — вставляет шапку с описанием,
автором, ORCID и лицензией.
Для файлов без ORCID — добавляет строку ORCID в существующую шапку.

ВАЖНО.
Не трогает файлы, где шапка уже есть и содержит ORCID.
Перед записью проверяет синтаксис.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

HEADER = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""{title}

{description}

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
'''

# (путь относительно ROOT, заголовок, описание)
FILES = [
    ("monograph/check_toc.py",
     "check_toc.py — проверка оглавления монографии.",
     "Читает PDF монографии и проверяет структуру оглавления:\n"
     "число записей, дубликаты, соответствие страниц."),
    ("monograph/find_overfull.py",
     "find_overfull.py — поиск переполненных строк в логе LaTeX.",
     "Парсит .log-файл и находит Overfull \\hbox с указанием\n"
     "страницы и величины переполнения."),
    ("monograph/fix_lagrange.py",
     "fix_lagrange.py — правка формулы Лагранжа в .tex.",
     "Одноразовый скрипт: заменяет формулу Лагранжа 26D\n"
     "на актуальную версию."),
    ("monograph/fix_lagrange2.py",
     "fix_lagrange2.py — вторая правка формулы Лагранжа.",
     "Уточняющая версия: правит остатки после fix_lagrange.py."),
    ("tools/make_tree_en.py",
     "make_tree_en.py — английская версия дерева теории.",
     "Берёт tools/theory_tree.py, переводит подписи узлов,\n"
     "легенду и заголовки на английский, сохраняет в\n"
     "tools/theory_tree_en.py (вывод — figures_en/)."),
    ("tools/make_visualizations_en.py",
     "make_visualizations_en.py — английские версии иллюстраций.",
     "Берёт tools/visualizations.py, переводит подписи осей,\n"
     "легенды и заголовки на английский, сохраняет в\n"
     "tools/visualizations_en.py (вывод — figures_en/)."),
    ("tools/patch_presentation.py",
     "patch_presentation.py — патч презентации v81.",
     "Добавляет слайды с новыми визуализациями в\n"
     "tools/make_presentation.py."),
    ("tools/patch_registry_cols.py",
     "patch_registry_cols.py — патч колонок реестра.",
     "Меняет структуру таблицы реестра: убирает колонку имён,\n"
     "оставляя символ, значение и статус."),
    ("tools/patch_tests.py",
     "patch_tests.py — патч восстановленных тестов.",
     "Исправляет 16 тестов в tests/test_core.py под реальный API\n"
     "модулей (b_top/b_spec, chi_at, nuclear.check_all и др.)."),
    ("upstream/omega4_physics_suite_v5_8.py",
     "omega4_physics_suite_v5_8.py — физический набор v5.8 (upstream).",
     "Исторический набор проверок v5.8: 58 тестов физики.\n"
     "Используется как эталон при сверке с v8x."),
]


def has_module_docstring(text: str) -> bool:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    return ast.get_docstring(tree) is not None


def main() -> int:
    added = 0
    skipped = 0
    for rel, title, desc in FILES:
        p = ROOT / rel
        if not p.exists():
            print(f"  нет файла: {rel}")
            continue
        text = p.read_text(encoding="utf-8-sig")

        if "ORCID" in text:
            skipped += 1
            continue

        if has_module_docstring(text):
            # шапка есть, но без ORCID — добавляем строку в docstring
            marker = '"""'
            idx = text.find(marker)
            if idx < 0:
                skipped += 1
                continue
            end = text.find(marker, idx + 3)
            if end < 0:
                skipped += 1
                continue
            insert = ("\n\nАвтор:     Сергей Викторович Матершов\n"
                      "ORCID:     0009-0009-0641-1357\n"
                      "Лицензия:  CC BY-NC-ND 4.0")
            new = text[:end] + insert + text[end:]
        else:
            # шапки нет — вставляем полную
            new = HEADER.format(title=title, description=desc) + text

        try:
            ast.parse(new)
        except SyntaxError as e:
            print(f"  ✗ синтаксис сломался: {rel}: {e}")
            continue

        p.write_text(new, encoding="utf-8")
        print(f"  ✓ {rel}")
        added += 1

    print(f"\nдобавлено: {added}, пропущено (уже есть ORCID): {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
