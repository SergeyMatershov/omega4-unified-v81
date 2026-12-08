#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""insert_figures.py — вставить иллюстрации в главы монографии v81.

Каждый рисунок вставляется в главу, где он уместен, с подписью
и ссылкой в тексте.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MONO = ROOT / "monograph" / "v81"


def figure_block(name: str, caption: str, label: str, width: str = "\\textwidth") -> str:
    return f"""
\\begin{{figure}}[htbp]
\\centering
\\includegraphics[width={width}]{{../figures/{name}.pdf}}
\\caption{{{caption}}}
\\label{{{label}}}
\\end{{figure}}
"""


# (файл, якорь, что вставить, заменить ли якорь)
INSERTS = [
    # 1. Цепочка чисел — в главу «Один выбор»
    ("02_core_axiom_betti.tex",
     "\\section{Что мы принимаем и что получаем}",
     figure_block(
         "chain_numbers",
         "Цепочка чисел теории: от одной аксиомы $h^{11}=6$ к физике. "
         "Каждый шаг — либо следствие определения, либо определение "
         "($c_2$), либо вычисление. Один вход порождает всю числовую "
         "структуру.",
         "fig:chain-numbers"),
     "before"),

    # 2. Разбиения и числа Бетти — в главу «Язык топологии»
    ("02_core_axiom_betti.tex",
     "\\section{Статус: следствие определения}",
     figure_block(
         "betti_partitions",
         "Числа Бетти классифицирующего пространства: разбиения числа 6 "
         "на части $\\geq 2$. Ровно четыре разбиения дают $\\beta_{12}=4$.",
         "fig:betti-partitions"),
     "before"),

    # 3. Бег констант — в главу о B_i
    ("07_phys_bi.tex",
     "\\section{Разделение на топологическую и спектральную части}",
     figure_block(
         "running_couplings",
         "Коэффициенты бега $B_i$, выведенные из $c_2=101$. "
         "Оранжевый — $B_1=32.833$, бирюзовый — $B_2=-16.833$, "
         "фиолетовый — $B_3=-21$.",
         "fig:running-couplings"),
     "before"),

    # 4. Массы фермионов — в главу о массах
    ("08a_phys_masses.tex",
     "\\section{Честная оценка результата}",
     figure_block(
         "fermion_masses",
         "Иерархия масс фермионов в логарифмической шкале: "
         "теория (цветные столбцы) против опыта (серые). "
         "Третье поколение совпадает точно, лёгкие — в факторе 2–8.",
         "fig:fermion-masses"),
     "before"),

    # 5. Спектр мембраны — в главу о мембране
    ("08b_phys_membrane.tex",
     "\\section{Щель и её смысл}",
     figure_block(
         "membrane_spectrum",
         "Спектр потенциала Пёшля--Теллера при $a=8$: "
         "$E_n = a^2-(a-n)^2$. Щель между первыми двумя уровнями "
         "$\\Delta E = 2a-1 = 15$ даёт масштаб $M_{\\text{SUSY}}$.",
         "fig:membrane-spectrum"),
     "before"),

    # 6. Лестница масштабов — в главу о скрытом секторе
    ("08d_phys_hidden.tex",
     "\\section{Связь с наблюдаемой физикой}",
     figure_block(
         "scales_ladder",
         "Лестница масштабов модели: от массы электрона до планковской. "
         "Зелёная зона — измерено, оранжевая — предсказано, "
         "фиолетовая — открыто.",
         "fig:scales-ladder"),
     "before"),

    # 7. Сверка топония — в главу о топонии
    ("09_pred_toponium_msusy.tex",
     "\\section{Итог сверки}",
     figure_block(
         "toponium_compare",
         "Сверка топония: модель (оранжевый) против измерений "
         "(красный) и NRQCD (синий). Масса и ширина совпадают, "
         "сечение неполно — модель не считает континуум $t\\bar t$.",
         "fig:toponium-compare"),
     "before"),
]


def main() -> int:
    done = 0
    for fname, anchor, block, where in INSERTS:
        path = MONO / fname
        if not path.exists():
            print(f"  нет файла: {fname}")
            continue
        text = path.read_text(encoding="utf-8")
        # уникальный маркер — имя файла рисунка (block содержит
        # \includegraphics{../figures/NAME.pdf})
        import re as _re
        _m = _re.search(r"\.\./figures/([A-Za-z0-9_]+)\.pdf", block)
        if _m and f"../figures/{_m.group(1)}.pdf" in text:
            print(f"  уже вставлено: {fname}")
            continue
        if anchor not in text:
            print(f"  якорь не найден в {fname}: {anchor[:45]}")
            continue
        if where == "before":
            text = text.replace(anchor, block + anchor, 1)
        else:
            text = text.replace(anchor, anchor + block, 1)
        path.write_text(text, encoding="utf-8")
        print(f"  вставлено: {fname}")
        done += 1
    print(f"\nвсего вставок: {done}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
