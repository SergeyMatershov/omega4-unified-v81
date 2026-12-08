#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_presentation.py — презентация теории Ω⁴-UNIFIED v81.

Создаёт PPTX: 16:9, тёмный акцентный стиль, вторая половина —
иллюстрации (дерево теории 2D и 3D).

Запуск bundled Python с python-pptx:
    "C:\\Users\\User\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe" tools/make_presentation.py

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "monograph" / "figures"
OUT = ROOT / "monograph" / "omega4_unified_v81_presentation.pptx"

# ─── палитра ───
BG = RGBColor(0x0F, 0x1B, 0x2D)        # тёмно-синий фон
FG = RGBColor(0xEC, 0xF0, 0xF5)        # светлый текст
ACCENT = RGBColor(0x4D, 0xC9, 0xF0)    # голубой акцент
GOLD = RGBColor(0xFF, 0xC8, 0x5C)      # золотой
GREEN = RGBColor(0x66, 0xBB, 0x6A)
RED = RGBColor(0xEF, 0x53, 0x50)
GREY = RGBColor(0x90, 0xA4, 0xAE)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def fill_bg(slide):
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = BG


def add_text(slide, text, *, x, y, w, h, size=20, color=FG, bold=False,
             align=PP_ALIGN.LEFT, font="Calibri", anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = font
    return tb


def add_bullets(slide, items, *, x, y, w, h, size=18, color=FG, spacing=8):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing)
        run = p.add_run()
        run.text = item
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.name = "Calibri"
    return tb


def accent_bar(slide, y):
    bar = slide.shapes.add_shape(1, Inches(0.7), y, Inches(2.2), Pt(4))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    return bar


def slide_title(prs, title, subtitle=None):
    s = blank(prs)
    fill_bg(s)
    add_text(s, title, x=Inches(0.7), y=Inches(0.55), w=Inches(11.9),
             h=Inches(0.9), size=34, color=FG, bold=True)
    accent_bar(s, Inches(1.42))
    if subtitle:
        add_text(s, subtitle, x=Inches(0.7), y=Inches(1.55),
                 w=Inches(11.9), h=Inches(0.5), size=16, color=ACCENT)
    return s


def footer(slide, num: int):
    add_text(slide,
             f"С. В. Матершов · ORCID 0009-0009-0641-1357 · "
             f"CC BY-NC-ND 4.0 · Ω⁴-UNIFIED v81",
             x=Inches(0.5), y=Inches(7.05), w=Inches(11.0),
             h=Inches(0.3), size=9, color=GREY)
    add_text(slide, str(num), x=Inches(12.5), y=Inches(7.05),
             w=Inches(0.5), h=Inches(0.3), size=9, color=GREY,
             align=PP_ALIGN.RIGHT)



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


def cover(prs):
    s = blank(prs)
    fill_bg(s)
    # декоративная линия
    bar = s.shapes.add_shape(1, Inches(0.9), Inches(1.9), Inches(1.6), Pt(5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = GOLD
    bar.line.fill.background()

    add_text(s, "Ω⁴-UNIFIED", x=Inches(0.9), y=Inches(0.75), w=Inches(11.5),
             h=Inches(1.0), size=54, color=FG, bold=True)
    add_text(s, "Топологическое происхождение физики",
             x=Inches(0.9), y=Inches(2.15), w=Inches(11.5), h=Inches(0.8),
             size=28, color=ACCENT)
    add_text(s, "Версия v81 · 20 ноября 2026",
             x=Inches(0.9), y=Inches(2.95), w=Inches(11.5), h=Inches(0.5),
             size=20, color=GREY)

    add_text(s, "Сергей Викторович Матершов",
             x=Inches(0.9), y=Inches(4.6), w=Inches(11.5), h=Inches(0.5),
             size=22, color=FG, bold=True)
    add_text(s, "ORCID 0009-0009-0641-1357",
             x=Inches(0.9), y=Inches(5.15), w=Inches(11.5), h=Inches(0.4),
             size=17, color=GOLD)
    add_text(s, "Лицензия CC BY-NC-ND 4.0",
             x=Inches(0.9), y=Inches(5.55), w=Inches(11.5), h=Inches(0.4),
             size=15, color=GREY)


def slide_problem(prs):
    s = slide_title(prs, "Загадка девятнадцати чисел",
                    "Стандартная модель точна до 12 знаков — но не объясняет свои параметры")
    add_bullets(s, [
        "Магнитный момент электрона: совпадение до 12 значащих цифр",
        "Но — 19 свободных параметров, которые берутся из опыта",
        "Масса электрона в 206.77 раза меньше мюона — почему 206.77?",
        "Масса топ-кварка в 338 000 раз больше электрона",
        "Современная физика на это не отвечает: измеряет и молчит",
    ], x=Inches(0.9), y=Inches(2.2), w=Inches(11.5), h=Inches(4.2), size=20)
    footer(s, 2)


def slide_idea(prs):
    s = slide_title(prs, "Идея: форма определяет физику",
                    "Дополнительные измерения свёрнуты — их форма задаёт числа")
    add_bullets(s, [
        "Аналогия: форма сосуда определяет звук",
        "h¹¹ = 6 — число Кэлеровых модулей (способы изменить размеры)",
        "h²¹ = 9 — число комплексно-структурных модулей (способы изменить форму)",
        "Топологические числа целые — их нельзя подогнать",
        "Одна аксиома: h¹¹ = 6. Всё остальное — следствия",
    ], x=Inches(0.9), y=Inches(2.2), w=Inches(11.5), h=Inches(4.2), size=20)
    footer(s, 3)


def slide_chain(prs):
    s = slide_title(prs, "Цепочка: от аксиомы к физике",
                    "Один вход — вся числовая структура")
    steps = [
        ("h¹¹ = 6", "аксиома"),
        ("β₁₂ = 4", "следствие"),
        ("c₂ = 101", "определение"),
        ("χ = 616", "следствие"),
        ("физика", "B_i, M_SUSY, массы"),
    ]
    x = Inches(0.75)
    for i, (main, sub) in enumerate(steps):
        box = s.shapes.add_shape(1, x, Inches(2.6), Inches(2.15), Inches(1.35))
        box.fill.solid()
        box.fill.fore_color.rgb = RGBColor(0x1B, 0x2E, 0x47)
        box.line.color.rgb = ACCENT
        box.line.width = Pt(1.2)
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = main
        r.font.size = Pt(22)
        r.font.bold = True
        r.font.color.rgb = GOLD
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = sub
        r2.font.size = Pt(13)
        r2.font.color.rgb = GREY
        x += Inches(2.45)

    add_text(s, "c₂ = 101 — ОПРЕДЕЛЕНИЕ, а не теорема: формула выбрана, "
                "но согласована с рангом SU(26)",
             x=Inches(0.9), y=Inches(4.9), w=Inches(11.5), h=Inches(0.9),
             size=18, color=GOLD)
    footer(s, 4)


def slide_tree_2d(prs):
    s = blank(prs)
    fill_bg(s)
    add_text(s, "Дерево теории: иерархия", x=Inches(0.5), y=Inches(0.25),
             w=Inches(12.3), h=Inches(0.6), size=26, color=FG, bold=True)
    img = FIG / "tree_theory_2d.png"
    # вписываем в слайд
    s.shapes.add_picture(str(img), Inches(0.35), Inches(0.9),
                         width=Inches(12.6))
    footer(s, 5)


def slide_tree_3d(prs):
    s = blank(prs)
    fill_bg(s)
    add_text(s, "Дерево теории: объёмная структура",
             x=Inches(0.5), y=Inches(0.25), w=Inches(12.3), h=Inches(0.6),
             size=26, color=FG, bold=True)
    img = FIG / "tree_theory_3d.png"
    s.shapes.add_picture(str(img), Inches(2.9), Inches(0.85),
                         height=Inches(6.05))
    footer(s, 6)


def slide_bridges(prs):
    s = slide_title(prs, "Пять мостов SU(26) ↔ BSU(26)",
                    "Точные равенства: группа и топология не независимы")
    rows = [
        "h¹¹·β₁₂ = N_eff·N_gen      →  24 = 24",
        "rank(SU26) = h¹¹·β₁₂ + β₀   →  25 = 25",
        "n(1) = rank + β₀            →  26 = 26",
        "c₂ = β₁₂·rank + β₀          →  101 = 101",
        "χ = 6c₂+10 = n(1)·24 − N_eff →  616 = 616",
    ]
    add_bullets(s, rows, x=Inches(1.2), y=Inches(2.3), w=Inches(11.0),
                h=Inches(3.6), size=21, color=GREEN, spacing=14)
    add_text(s, "Главный мост: определение c₂ эквивалентно c₂ = β₁₂·rank + β₀",
             x=Inches(0.9), y=Inches(6.0), w=Inches(11.5), h=Inches(0.6),
             size=17, color=GOLD)
    footer(s, 7)


def slide_bi(prs):
    s = slide_title(prs, "Бег констант из топологии",
                    "B_i выводятся из c₂ = 101")
    add_bullets(s, [
        "B₁ = (2·101 − 5)/6 = 32.833",
        "B₂ = −101/6 = −16.833",
        "B₃ = −(101 + 25)/6 = −21.000",
        "b_i^KTP = (160/9, 10/3, −1/3)",
        "Сверка: α_s(M_Z) = 0.11828 против 0.1179 (откл. ~2%)",
    ], x=Inches(0.9), y=Inches(2.2), w=Inches(11.5), h=Inches(4.0), size=21,
        color=FG, spacing=12)
    footer(s, 8)


def slide_masses(prs):
    s = slide_title(prs, "Массы фермионов: иерархия из зарядов",
                    "Механизм Фроггатта–Нильсена: m ∝ ε_FN^q")
    add_bullets(s, [
        "Заряды из CY3: up [0, 4, 8], down [0, 3.13, 5.14], lepton [0, 1.67, 5.56]",
        "Третье поколение — калибровка (t, b, τ совпадают точно)",
        "Второе поколение — в пределах фактора 1.2–2.5",
        "Первое поколение — в пределах фактора 2.5–8",
        "Иерархия на пять порядков воспроизводится",
    ], x=Inches(0.9), y=Inches(2.2), w=Inches(11.5), h=Inches(4.0), size=20)
    footer(s, 9)


def slide_toponium(prs):
    s = slide_title(prs, "Топоний: первое подтверждение",
                    "Масса и ширина совпали с измерениями CMS и ATLAS")
    rows = [
        ("Масса", "343.54 ГэВ", "343 ГэВ (CMS, ATLAS)", "0.16%  ✓"),
        ("Ширина", "2.8463 ГэВ", "2.8 ГэВ (ATLAS)", "1.65%  ✓"),
        ("Сечение", "4.54 пб", "9.05 пб", "неполно"),
    ]
    y = Inches(2.3)
    for name, model, exp, verdict in rows:
        col = GREEN if "✓" in verdict else GOLD
        add_text(s, name, x=Inches(0.9), y=y, w=Inches(1.8), h=Inches(0.5),
                 size=20, color=ACCENT, bold=True)
        add_text(s, model, x=Inches(2.8), y=y, w=Inches(3.0), h=Inches(0.5),
                 size=20, color=FG)
        add_text(s, exp, x=Inches(6.0), y=y, w=Inches(3.2), h=Inches(0.5),
                 size=20, color=GREY)
        add_text(s, verdict, x=Inches(9.4), y=y, w=Inches(3.2), h=Inches(0.5),
                 size=20, color=col, bold=True)
        y += Inches(0.75)
    add_text(s, "Сечение: модель считает только резонанс, без континуума tt̄ — честная неполнота",
             x=Inches(0.9), y=Inches(5.2), w=Inches(11.5), h=Inches(0.8),
             size=16, color=GOLD)
    footer(s, 10)


def slide_msusy(prs):
    s = slide_title(prs, "Масштаб суперсимметрии",
                    "M_SUSY = (2a−1)·M_EW = 15·246.22 = 3.6933 ТэВ")
    add_bullets(s, [
        "Спектр мембраны: E_n = a² − (a−n)²,  a = N_eff = 8",
        "Щель: ΔE = 2a − 1 = 15",
        "M_SUSY = 15 × 246.22 = 3.6933 ТэВ",
        "Лимит LHC (ATLAS 2025): глюино < 2.25 ТэВ — не исключено",
        "HL-LHC дотянется до ~3.8 ТэВ — предсказание фальсифицируемо",
    ], x=Inches(0.9), y=Inches(2.2), w=Inches(11.5), h=Inches(4.0), size=20)
    footer(s, 11)


def slide_predictions(prs):
    s = slide_title(prs, "Тридцать шесть предсказаний",
                    "Часть проверена, часть ждёт коллайдеров")
    add_bullets(s, [
        "Подтверждено опытом: 2 (масса, ширина топония)",
        "Согласуется с наблюдениями: 6 (n_s, H_0, Ω_DM, Λ, G, α_s)",
        "Ждёт проверки: 20 (W′, Z′, глюбол 607.65 ГэВ, Σm_ν)",
        "Вне досягаемости: 5 (M_58, M_R, M_26)",
        "Служебные: 3",
    ], x=Inches(0.9), y=Inches(2.2), w=Inches(11.5), h=Inches(4.0), size=20)
    footer(s, 12)


def slide_limits(prs):
    s = slide_title(prs, "Границы: что остаётся открытым",
                    "Теория, называющая границы, может быть проверена")
    add_bullets(s, [
        "Континуум tt̄ в сечении топония — нужен численный NRQCD",
        "Редукция 26D → 4D: объёмы V_CY и V_T16 не фиксированы",
        "Модель масс: 22 точки, 11 параметров подгонки",
        "Углы CKM и PMNS — не предсказываются",
        "NEF при r = 3 — открыт (при r = 2 решён)",
    ], x=Inches(0.9), y=Inches(2.2), w=Inches(11.5), h=Inches(4.0), size=20,
        color=RGBColor(0xFF, 0xB7, 0x4D))
    footer(s, 13)


def slide_final(prs):
    s = blank(prs)
    fill_bg(s)
    bar = s.shapes.add_shape(1, Inches(0.9), Inches(2.5), Inches(1.6), Pt(5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = GOLD
    bar.line.fill.background()

    add_text(s, "Ω⁴-UNIFIED v81", x=Inches(0.9), y=Inches(1.0),
             w=Inches(11.5), h=Inches(0.9), size=44, color=FG, bold=True)
    add_text(s, "Физика — следствие формы дополнительных измерений",
             x=Inches(0.9), y=Inches(2.7), w=Inches(11.5), h=Inches(0.7),
             size=24, color=ACCENT)
    add_text(s, "Сергей Викторович Матершов",
             x=Inches(0.9), y=Inches(4.3), w=Inches(11.5), h=Inches(0.5),
             size=22, color=FG, bold=True)
    add_text(s, "ORCID 0009-0009-0641-1357  ·  CC BY-NC-ND 4.0",
             x=Inches(0.9), y=Inches(4.85), w=Inches(11.5), h=Inches(0.4),
             size=17, color=GOLD)
    add_text(s, "Монография: 125 страниц · 27 глав · 7 приложений",
             x=Inches(0.9), y=Inches(5.5), w=Inches(11.5), h=Inches(0.4),
             size=15, color=GREY)


def main() -> int:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    cover(prs)
    slide_problem(prs)
    slide_idea(prs)
    slide_chain(prs)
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
    slide_limits(prs)
    slide_final(prs)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT))
    print(f"создана презентация: {OUT}")
    print(f"  слайдов: {len(prs.slides)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
