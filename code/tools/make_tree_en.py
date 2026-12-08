#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_tree_en.py — английская версия дерева теории.

Берёт tools/theory_tree.py, переводит подписи узлов, легенду
и заголовки на английский, сохраняет в tools/theory_tree_en.py.
Вывод — monograph/figures_en/.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
import pathlib

src = pathlib.Path(r'C:\Users\User\Desktop\work_1\model_v81\tools\theory_tree.py')
dst = pathlib.Path(r'C:\Users\User\Desktop\work_1\model_v81\tools\theory_tree_en.py')
c = src.read_text(encoding='utf-8')

c = c.replace('OUT_DIR = ROOT / "monograph" / "figures"',
              'OUT_DIR = ROOT / "monograph" / "figures_en"')

REPL = [
    # nodes
    ('("bi",       "B_i (бег)",        4, "physics")',
     '("bi",       "B_i (running)",    4, "physics")'),
    ('("msusy",    "M_SUSY = 3.69 ТэВ", 4, "physics")',
     '("msusy",    "M_SUSY = 3.69 TeV", 4, "physics")'),
    ('("toponium", "топоний 343.54 ГэВ", 5, "experiment")',
     '("toponium", "toponium 343.54 GeV", 5, "experiment")'),
    ('("topwidth", "ширина 2.84 ГэВ",    5, "experiment")',
     '("topwidth", "width 2.8463 GeV",    5, "experiment")'),
    ('("topsigma", "σ = 4.54 пб",        5, "experiment")',
     '("topsigma", "σ = 4.54 pb",        5, "experiment")'),
    # legend
    ('"axiom":      "Аксиомы (вход)"', '"axiom":      "Axioms (input)"'),
    ('"definition": "Определения"', '"definition": "Definitions"'),
    ('"topology":   "Топология"', '"topology":   "Topology"'),
    ('"group":      "Группы симметрии"', '"group":      "Symmetry groups"'),
    ('"physics":    "Физика"', '"physics":    "Physics"'),
    ('"experiment": "Сверка с опытом"', '"experiment": "Comparison with experiment"'),
    # 2D titles
    ('"ДЕРЕВО ТЕОРИИ Ω⁴-UNIFIED v81\\n"',
     '"THEORY TREE OF Ω⁴-UNIFIED v81\\n"'),
    ('"От одной аксиомы до сверки с экспериментом"',
     '"From a single axiom to comparison with experiment"'),
    ('0: "УРОВЕНЬ 0 — аксиомы"', '0: "LEVEL 0 — axioms"'),
    ('1: "УРОВЕНЬ 1 — определения"', '1: "LEVEL 1 — definitions"'),
    ('2: "УРОВЕНЬ 2 — топология"', '2: "LEVEL 2 — topology"'),
    ('3: "УРОВЕНЬ 3 — группы"', '3: "LEVEL 3 — groups"'),
    ('4: "УРОВЕНЬ 4 — физика"', '4: "LEVEL 4 — physics"'),
    ('5: "УРОВЕНЬ 5 — сверка с опытом"', '5: "LEVEL 5 — comparison with experiment"'),
    ('fontsize=17, fontweight="bold", pad=18,',
     'fontsize=17, fontweight="bold", pad=18,'),
    ('title="Категории"', 'title="Categories"'),
    # axis labels
    ('ax.set_xlabel("позиция в уровне", labelpad=12, fontsize=10)',
     'ax.set_xlabel("position within a level", labelpad=12, fontsize=10)'),
    ('ax.set_ylabel("категория", labelpad=12, fontsize=10)',
     'ax.set_ylabel("category", labelpad=12, fontsize=10)'),
    ('ax.set_zlabel("уровень вывода", labelpad=12, fontsize=10)',
     'ax.set_zlabel("level of derivation", labelpad=12, fontsize=10)'),
    ('[f"уровень {lv}" for lv in all_levels]',
     '[f"level {lv}" for lv in all_levels]'),
    # 3D title
    ('"ДЕРЕВО ТЕОРИИ Ω⁴-UNIFIED v81 — объёмная структура\\n"',
     '"THEORY TREE OF Ω⁴-UNIFIED v81 — volumetric structure\\n"'),
    ('"Вертикаль: от аксиом к опыту. Плоскость: категории величин."',
     '"Vertical: from axioms to experiment. Plane: categories of quantities."'),
    # author signature (if any)
    ('"С. В. Матершов  ·  ORCID 0009-0009-0641-1357  ·  "',
     '"S. V. Matershov  ·  ORCID 0009-0009-0641-1357  ·  "'),
]

n = 0
missing = []
for old, new in REPL:
    if old in c:
        c = c.replace(old, new)
        n += 1
    else:
        missing.append(old)

dst.write_text(c, encoding='utf-8')
print(f"replaced: {n}, written: {dst}")
if missing:
    print(f"not found ({len(missing)}):")
    for m in missing[:10]:
        print("  ", m[:70])
