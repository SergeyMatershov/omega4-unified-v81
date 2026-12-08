#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""patch_presentation.py — патч презентации v81.

Добавляет слайды с новыми визуализациями в
tools/make_presentation.py.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
import pathlib

p = pathlib.Path(r'C:\Users\User\Desktop\work_1\model_v81\tools\make_presentation.py')
c = p.read_text(encoding='utf-8')

# 1. функция slide_figure
func = '''

def slide_figure(prs, name, title, subtitle, num, *,
                 width_in=None, height_in=None, x_in=None, y_in=0.95):
    """Слайд с рисунком."""
    s = blank(prs)
    fill_bg(s)
    add_text(s, title, x=Inches(0.5), y=Inches(0.18), w=Inches(12.3),
             h=Inches(0.6), size=24, color=FG, bold=True)
    add_text(s, subtitle, x=Inches(0.5), y=Inches(0.7), w=Inches(12.3),
             h=Inches(0.4), size=13, color=ACCENT)
    img = FIG / f"{name}.png"
    kw = {}
    if width_in:
        kw["width"] = Inches(width_in)
        xs = x_in if x_in is not None else max(0.2, (13.333 - width_in) / 2)
    elif height_in:
        kw["height"] = Inches(height_in)
        xs = x_in if x_in is not None else 0.3
    else:
        kw["width"] = Inches(12.6)
        xs = 0.35
    s.shapes.add_picture(str(img), Inches(xs), Inches(y_in), **kw)
    footer(s, num)
    return s


def cover'''

c = c.replace('\ndef cover', func, 1)

# 2. новые слайды в main()
old = '''    slide_chain(prs)
    slide_tree_2d(prs)
    slide_tree_3d(prs)
    slide_bridges(prs)
    slide_bi(prs)
    slide_masses(prs)
    slide_toponium(prs)
    slide_msusy(prs)
    slide_predictions(prs)
    slide_limits(prs)'''

new = '''    slide_chain(prs)
    slide_figure(prs, "chain_numbers", "Цепочка чисел — визуально",
                 "Один вход: h11 = 6. Далее — определения и следствия",
                 5, width_in=12.4, y_in=1.3)
    slide_tree_2d(prs)
    slide_tree_3d(prs)
    slide_figure(prs, "betti_partitions", "Числа Бетти: разбиения",
                 "Четыре разбиения 6 на части >= 2 дают beta12 = 4", 8,
                 width_in=10.5, y_in=1.35)
    slide_bridges(prs)
    slide_figure(prs, "running_couplings", "Бег констант из топологии",
                 "B1 = 32.8, B2 = -16.8, B3 = -21.0 (из c2 = 101)", 10,
                 width_in=10.5, y_in=1.35)
    slide_figure(prs, "fermion_masses", "Иерархия масс фермионов",
                 "Теория (цвет) против опыта (серый), логарифмическая шкала",
                 11, width_in=11.5, y_in=1.3)
    slide_figure(prs, "membrane_spectrum", "Спектр мембраны и щель",
                 "E_n = a2-(a-n)2; щель 2a-1 = 15 даёт M_SUSY", 12,
                 width_in=12.2, y_in=1.3)
    slide_toponium(prs)
    slide_figure(prs, "toponium_compare", "Топоний: сверка визуально",
                 "Масса и ширина подтверждены; сечение неполно", 14,
                 width_in=12.4, y_in=1.3)
    slide_msusy(prs)
    slide_figure(prs, "scales_ladder", "Лестница масштабов",
                 "От массы электрона до планковской", 16,
                 width_in=11.5, y_in=1.3)
    slide_predictions(prs)
    slide_limits(prs)'''

c = c.replace(old, new, 1)
p.write_text(c, encoding='utf-8')
print("патч применён:", "slide_figure" in c and "betti_partitions" in c)
