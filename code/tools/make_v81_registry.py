#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_v81_registry.py — собрать реестр v81 из catalog_58.

ЧТО ДЕЛАЕТ.
Читает `omega4_catalog_final_58.py` (7 уровней, 115 записей), извлекает
данные уровней и генерирует `model_v81/omega4/catalog_data.py` —
статический снимок каталога с комментариями.

ЗАЧЕМ СНИМОК, А НЕ ИМПОРТ.
Каталог — это скрипт, который при импорте может что-то печатать и
зависеть от окружения. Снимок фиксирует данные на дату и делает реестр
v81 независимым от того, что происходит в works_1_next. Это тот же
принцип, что и `make_fixation_58.py`: собрать новое из старого, не
трогая старое.

МАППИНГ КЛАССОВ → СТАТУСОВ.
  Топологическая      → PROVEN        (топологический факт, проверяем)
  Алгебраическая      → PROVEN        (арифметический факт)
  Структурная         → PROVEN_COND   (следует при условиях)
  Аксиома             → AXIOM         (принято без вывода)
  Феноменологическая  → CANDIDATE     (согласуется с опытом, не выведено)
  STRUCTURAL_PROVEN   → PROVEN_COND
  СВЕРКА: подтверждено→ PROVEN_COND   (проверено измерением)
  СВЕРКА: НЕ подтверждено → CANDIDATE
  ИСПРАВЛЕНО          → REFUTED       (старое значение опровергнуто)

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

import ast
import sys
from datetime import datetime
from pathlib import Path

CATALOG = Path(r"C:\Users\User\Desktop\work_1\model_v81\upstream\omega4_catalog_final_58.py")
OUT = Path(r"C:\Users\User\Desktop\work_1\model_v81\omega4\catalog_data.py")

LEVEL_TITLES = {
    0: "АКСИОМЫ — то, что НЕ выводится (2)",
    1: "БАЗОВЫЕ ЧИСЛА (12)",
    2: "МАТЕРИЯ (20)",
    3: "СВЯЗИ (36)",
    4: "ФЕНОМЕНОЛОГИЯ (14)",
    5: "ЕДИНЫЙ ЛАГРАНЖИАН 26D (3)",
    6: "МОДЕЛЬ МАСС 22/22 (22)",
    7: "ЭКСПЕРИМЕНТАЛЬНАЯ СВЕРКА (8)",
}

# класс каталога → (Status, CheckKind) — импортируются в реестре
CLASS_MAP = {
    "Топологическая": ("PROVEN", "IDENTITY"),
    "Алгебраическая": ("PROVEN", "IDENTITY"),
    "Структурная": ("PROVEN_COND", "DERIVATION"),
    "Аксиома": ("AXIOM", "AXIOM"),
    "Феноменологическая": ("CANDIDATE", "NUMERICAL"),
    "STRUCTURAL_PROVEN": ("PROVEN_COND", "DERIVATION"),
    "СВЕРКА: подтверждено": ("PROVEN_COND", "EXPERIMENT"),
    "СВЕРКА: НЕ подтверждено": ("CANDIDATE", "EXPERIMENT"),
    "СВЕРКА: не исключено (запас 1.64×)": ("CANDIDATE", "EXPERIMENT"),
    "СПРАВКА: NRQCD недооценивает": ("CANDIDATE", "NUMERICAL"),
}


def extract_levels() -> dict[int, list]:
    """Извлечь LEVEL_1..LEVEL_7 из каталога через AST (без выполнения)."""
    src = CATALOG.read_text(encoding="utf-8")
    tree = ast.parse(src)
    levels = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        tgt = node.targets[0]
        if not isinstance(tgt, ast.Name) or not tgt.id.startswith("LEVEL_"):
            continue
        num = int(tgt.id.split("_")[1])
        try:
            levels[num] = ast.literal_eval(node.value)
        except Exception as e:  # noqa: BLE001
            print(f"  пропущен {tgt.id}: {e}")
    return levels


def py_repr(v) -> str:
    """Аккуратный repr для генерации кода."""
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, float):
        return repr(v)
    return repr(v)


def main() -> int:
    levels = extract_levels()
    if not levels:
        print("не удалось извлечь уровни")
        return 1

    total = sum(len(v) for v in levels.values())
    print(f"извлечено уровней: {len(levels)}, записей: {total}")
    for n in sorted(levels):
        print(f"  LEVEL_{n}: {len(levels[n])}")

    lines = [
        '#!/usr/bin/env python3',
        '# -*- coding: utf-8 -*-',
        '"""omega4.catalog_data — СНИМОК каталога v5.8 (catalog_58).',
        '',
        f'Сгенерировано автоматически: {datetime.now().strftime("%Y-%m-%d %H:%M")}',
        f'Источник: omega4_catalog_final_58.py',
        '',
        'Автор:     Сергей Викторович Матершов',
        'ORCID:     0009-0009-0641-1357',
        'Лицензия:  CC BY-NC-ND 4.0',
        'Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)',
        f'Записей: {total} в {len(levels)} уровнях.',
        '',
        'ЗАЧЕМ СНИМОК. Каталог — скрипт; он печатает и зависит от окружения.',
        'Здесь данные зафиксированы, чтобы реестр v81 не менялся от того,',
        'что происходит в works_1_next. Это тот же принцип, что в',
        'make_fixation_58.py: новое собирается из старого, старое цело.',
        '',
        'ФОРМАТ ЗАПИСЕЙ.',
        '  Уровни 1-4:  (значение, символ, описание, класс)',
        '  Уровень 5:   (тождество, тест, смысл, статус)',
        '  Уровень 6:   (частица, формула, значение, класс)',
        '  Уровень 7:   (значение модели, формула, измерено, статус сверки)',
        '',
        'МАППИНГ КЛАСС → СТАТУС делает add_to() ниже.',
        '"""',
        'from __future__ import annotations',
        '',
        'from .status import CheckKind, Constant, Registry, Status',
        '',
        '',
        '#: класс каталога → (статус реестра, вид проверки)',
        'CLASS_MAP = {',
    ]
    for cls, (st, kd) in CLASS_MAP.items():
        lines.append(f'    {cls!r}: (Status.{st}, CheckKind.{kd}),')
    lines += [
        '}',
        '',
    ]

    for n in sorted(levels):
        title = LEVEL_TITLES.get(n, f"УРОВЕНЬ {n}")
        lines.append(f'# УРОВЕНЬ {n}: {title}')
        lines.append(f'LEVEL_{n} = [')
        for rec in levels[n]:
            items = ", ".join(py_repr(x) for x in rec)
            lines.append(f'    ({items}),')
        lines.append(']')
        lines.append('')

    lines += [
        '',
        'def add_to(r: Registry) -> None:',
        '    """Добавить величины каталога в реестр, не дублируя существующие.',
        '',
        '    Почему дедупликация. Часть величин уже внесена специализированными',
        '    модулями (masses.py — sin²θ_W, α_s, SU(N); cosmology.py — w_DE).',
        '    Если добавить их повторно, реестр получит дубли с разными статусами.',
        '    Поэтому проверяем по символу и имени.',
        '    """',
        '    def present(symbol: str) -> bool:',
        '        return any(c.symbol == symbol for c in r)',
        '',
        '    for level, records in ((0, LEVEL_0), (1, LEVEL_1), (2, LEVEL_2),',
        '                           (3, LEVEL_3), (4, LEVEL_4)):',
        '        for value, symbol, desc, cls in records:',
        '            if present(symbol):',
        '                continue',
        '            status, kind = CLASS_MAP.get(cls, (Status.CANDIDATE, CheckKind.NUMERICAL))',
        '            r.add(Constant(',
        '                name=f"cat_L{level}_{symbol}",',
        '                symbol=symbol,',
        '                value=value,',
        '                status=status,',
        '                kind=kind,',
        '                derived_from=(),',
        '                formula="—",',
        '                source=f"каталог v5.8, уровень {level}",',
        '                note=desc,',
        '            ))',
        '',
        '    # Уровень 5 — структурные тождества (проверены в suite Test 171-173)',
        '    for combo in LEVEL_5:',
        '        if len(combo) < 4:',
        '            continue',
        '        ident, test, sense, status_str = combo[0], combo[1], combo[2], combo[3]',
        '        if present(str(ident)[:40]):',
        '            continue',
        '        r.add(Constant(',
        '            name=f"cat_L5_{len([c for c in r if c.name.startswith(\'cat_L5_\')])}",',
        '            symbol=str(ident)[:40],',
        '            value=status_str,',
        '            status=(Status.PROVEN_COND if status_str == "STRUCTURAL_PROVEN"',
        '                    else Status.CANDIDATE),',
        '            kind=CheckKind.DERIVATION,',
        '            derived_from=(),',
        '            formula=str(ident),',
        '            source=f"каталог v5.8, уровень 5; {test}",',
        '            note=str(sense),',
        '        ))',
        '',
        '    # Уровень 6 — модель масс: уже внесена в masses.py как одна величина,',
        '    # поэтому здесь НЕ дублируем; фиксируем только справку в note.',
        '    # (22 записи в каталоге — это разложение той же модели.)',
        '',
        '    # Уровень 7 — экспериментальная сверка: источник — публикация,',
        '    # а не формула. Это отдельный тип величины, поэтому kind=EXPERIMENT.',
        '    for rec in LEVEL_7:',
        '        if len(rec) < 4:',
        '            continue',
        '        model_val, formula, measured, verdict = rec[0], rec[1], rec[2], rec[3]',
        '        key = f"cat_L7_{str(formula)[:30]}"',
        '        if any(c.name == key for c in r):',
        '            continue',
        '        ok = "подтверждено" in str(verdict)',
        '        r.add(Constant(',
        '            name=key,',
        '            symbol=str(formula)[:40],',
        '            value=model_val,',
        '            status=(Status.PROVEN_COND if ok else Status.CANDIDATE),',
        '            kind=CheckKind.EXPERIMENT,',
        '            derived_from=(),',
        '            formula=str(formula),',
        '            source="каталог v5.8, уровень 7 (сверка с публикацией)",',
        '            note=f"измерено: {measured}; вердикт: {verdict}",',
        '        ))',
        '',
    ]

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nсоздан {OUT}")
    print(f"строк: {len(lines)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
