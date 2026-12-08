#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""visualizations.py — набор иллюстраций для понимания теории v81.

Создаёт профессиональные графики, которые объясняют ключевые идеи:
  1. chain_numbers      — цепочка h11 → β12 → c2 → χ → физика
  2. betti_partitions   — разбиения 6 и числа Бетти (β12 = 4)
  3. membrane_spectrum  — спектр Пёшля–Теллера и щель 2a−1
  4. fermion_masses     — иерархия масс: теория vs опыт (log-шкала)
  5. toponium_compare   — сверка топония с CMS/ATLAS/NRQCD
  6. scales_ladder      — лестница масштабов: V20, M_SUSY, M26, M58
  7. running_couplings  — B_i из топологии против эксперимента

Все рисунки подписываются авторством и ORCID.

Запуск:
    python tools/visualizations.py

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "monograph" / "figures"

# ─── единая палитра ───
C_AXIOM = "#2E7D32"
C_DEF = "#1565C0"
C_TOPO = "#6A1B9A"
C_GROUP = "#00838F"
C_PHYS = "#EF6C00"
C_EXP = "#C62828"
C_GREY = "#78909C"
C_LIGHT = "#ECEFF1"

FC = "white"
SIGNATURE = ("С. В. Матершов  ·  ORCID 0009-0009-0641-1357  ·  "
             "CC BY-NC-ND 4.0  ·  Ω⁴-UNIFIED v81")


def save(fig, name: str) -> None:
    """Сохранить рисунок с подписью автора."""
    fig.text(0.99, 0.005, SIGNATURE, ha="right", va="bottom",
             fontsize=7.5, color=C_GREY, style="italic")
    png = OUT / f"{name}.png"
    pdf = OUT / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor=FC)
    fig.savefig(pdf, bbox_inches="tight", facecolor=FC)
    plt.close(fig)
    print(f"  создан {name}.png ({png.stat().st_size//1024} КБ)")


# ═══════════════════════════════════════════════════════════════════════════
# 1. ЦЕПОЧКА ЧИСЕЛ
# ═══════════════════════════════════════════════════════════════════════════
def draw_chain() -> None:
    """Цепочка чисел: h11 -> beta12 -> c2 -> chi -> физика (схема с пояснениями)."""
    fig, ax = plt.subplots(figsize=(13, 5.2), facecolor=FC)

    nodes = [
        ("$h^{11}=6$", "аксиома", C_AXIOM),
        ("$\\beta_{12}=4$", "следствие", C_DEF),
        ("$c_2=101$", "определение", C_DEF),
        ("$\\chi=616$", "следствие", C_TOPO),
        ("физика", "$B_i$, $M_{\\rm SUSY}$", C_PHYS),
    ]
    xs = np.linspace(1.2, 11.8, len(nodes))

    for i, (main, sub, col) in enumerate(nodes):
        x = xs[i]
        box = FancyBboxPatch((x - 0.95, 2.0), 1.9, 1.5,
                             boxstyle="round,pad=0.05,rounding_size=0.18",
                             linewidth=2.0, edgecolor=col,
                             facecolor=col + "14", zorder=3)
        ax.add_patch(box)
        ax.text(x, 3.02, main, ha="center", va="center", fontsize=17,
                fontweight="bold", color=col, zorder=4)
        ax.text(x, 2.38, sub, ha="center", va="center", fontsize=10,
                color=C_GREY, style="italic", zorder=4)

    # стрелки
    for i in range(len(nodes) - 1):
        arr = FancyArrowPatch((xs[i] + 0.98, 2.75), (xs[i + 1] - 0.98, 2.75),
                              arrowstyle="-|>", mutation_scale=22,
                              color=C_GREY, linewidth=2.0, zorder=2)
        ax.add_patch(arr)

    # пояснения формул
    notes = [
        r"$p_{\geq2}(6)$",
        r"$6\beta_{12}^2+\beta_0+\beta_0\beta_{12}$",
        r"$6c_2+10$",
        r"$c_2\to B_i\to$ РГ",
    ]
    for i, txt in enumerate(notes):
        ax.text((xs[i] + xs[i + 1]) / 2, 1.35, txt, ha="center", va="center",
                fontsize=9.5, color=C_GREY)

    ax.text(6.5, 4.75, "Один вход — вся числовая структура теории",
            ha="center", va="center", fontsize=15, fontweight="bold",
            color="#263238")
    ax.text(6.5, 0.75,
            "$c_2$ — ОПРЕДЕЛЕНИЕ: формула выбрана, но эквивалентна "
            "$c_2=\\beta_{12}\\cdot{\\rm rank}+\\beta_0$",
            ha="center", va="center", fontsize=11, color=C_DEF)

    ax.set_xlim(0, 13)
    ax.set_ylim(0.3, 5.2)
    ax.axis("off")
    save(fig, "chain_numbers")


# ═══════════════════════════════════════════════════════════════════════════
# 2. РАЗБИЕНИЯ И ЧИСЛА БЕТТИ
# ═══════════════════════════════════════════════════════════════════════════
def draw_betti() -> None:
    """Разбиения числа 6 на части >= 2 дают beta12 = 4 (числа Бетти)."""
    fig, ax = plt.subplots(figsize=(11, 5.6), facecolor=FC)

    parts = [
        ("(6)", "6"),
        ("(4, 2)", "4 + 2"),
        ("(3, 3)", "3 + 3"),
        ("(2, 2, 2)", "2 + 2 + 2"),
    ]
    for i, (label, expanded) in enumerate(parts):
        y = 4.2 - i * 1.15
        # блоки разбиения
        nums = [int(c) for c in expanded.split(" + ")]
        x = 5.4
        for n in nums:
            w = 0.9 if n <= 3 else 0.9
            box = FancyBboxPatch((x, y - 0.32), w, 0.64,
                                 boxstyle="round,pad=0.03,rounding_size=0.1",
                                 linewidth=1.5, edgecolor=C_DEF,
                                 facecolor=C_DEF + "20")
            ax.add_patch(box)
            ax.text(x + w / 2, y, str(n), ha="center", va="center",
                    fontsize=13, color=C_DEF, fontweight="bold")
            x += w + 0.22
        ax.text(4.9, y, label, ha="right", va="center", fontsize=14,
                fontweight="bold", color="#263238")

    ax.text(9.4, 4.2, "=  $\\beta_{12}$", ha="left", va="center",
            fontsize=15, color=C_TOPO, fontweight="bold")
    ax.text(9.4, 3.05, "", ha="left", va="center")

    # итог
    ax.text(6.5, 0.55,
            "Разбиения числа 6 на части $\\geq 2$ дают $\\beta_{12}(B\\mathrm{SU}(26)) = 4$",
            ha="center", va="center", fontsize=12.5, color=C_TOPO)
    ax.text(6.5, 5.25,
            "Числа Бетти классифицирующего пространства",
            ha="center", va="center", fontsize=15, fontweight="bold",
            color="#263238")

    ax.set_xlim(0, 12)
    ax.set_ylim(0.2, 5.7)
    ax.axis("off")
    save(fig, "betti_partitions")


# ═══════════════════════════════════════════════════════════════════════════
# 3. СПЕКТР МЕМБРАНЫ
# ═══════════════════════════════════════════════════════════════════════════
def draw_membrane() -> None:
    """Спектр Пёшля-Теллера E_n и щель 2a-1 = 15 -> M_SUSY."""
    a = 8
    ns = np.arange(0, a + 1)
    E = a**2 - (a - ns) ** 2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4),
                                   gridspec_kw={"width_ratios": [1.1, 1]},
                                   facecolor=FC)

    # ─── уровни ───
    for n, e in zip(ns, E):
        ax1.hlines(e, 0, 1, color=C_PHYS if n else C_AXIOM, linewidth=3.5)
        ax1.text(1.08, e, f"$E_{n}$ = {e}", va="center", fontsize=10.5,
                 color="#37474F")

    # щель
    ax1.annotate("", xy=(0.5, E[1]), xytext=(0.5, E[0]),
                 arrowprops=dict(arrowstyle="<|-|>", color=C_EXP, lw=2.2))
    ax1.text(0.55, (E[0] + E[1]) / 2, "  $\\Delta E = 2a-1 = 15$",
             va="center", fontsize=12.5, color=C_EXP, fontweight="bold")

    ax1.set_xlim(0, 1.85)
    ax1.set_ylim(-4, 66)
    ax1.set_ylabel("Энергия уровня", fontsize=12)
    ax1.set_title("Спектр Пёшля–Теллера: $E_n = a^2-(a-n)^2$, $a=8$",
                  fontsize=12.5, fontweight="bold")
    ax1.set_xticks([])
    ax1.grid(axis="y", alpha=0.25)

    # ─── формула M_SUSY ───
    ax2.axis("off")
    ax2.text(0.5, 0.82, "Щель между первыми двумя уровнями", ha="center",
             fontsize=12, color=C_GREY)
    ax2.text(0.5, 0.66, "$\\Delta E = E_1 - E_0 = 2a - 1$", ha="center",
             fontsize=17, color=C_DEF, fontweight="bold")
    ax2.text(0.5, 0.48, "при $a = N_{\\rm eff} = 8$:", ha="center",
             fontsize=12, color=C_GREY)
    ax2.text(0.5, 0.34, "$\\Delta E = 15$", ha="center", fontsize=20,
             color=C_PHYS, fontweight="bold")
    ax2.text(0.5, 0.16,
             "$M_{\\rm SUSY} = \\Delta E\\cdot M_{\\rm EW}"
             "= 15 \\cdot 246.22$ ГэВ $= 3.69$ ТэВ",
             ha="center", fontsize=13, color="#263238")
    ax2.text(0.5, 0.04, "предсказание, проверяемое на HL-LHC",
             ha="center", fontsize=10, color=C_GREY, style="italic")

    fig.suptitle("Откуда берётся масштаб суперсимметрии",
                 fontsize=15, fontweight="bold", y=1.02)
    save(fig, "membrane_spectrum")


# ═══════════════════════════════════════════════════════════════════════════
# 4. МАССЫ ФЕРМИОНОВ
# ═══════════════════════════════════════════════════════════════════════════
def draw_masses() -> None:
    """Иерархия масс фермионов: теория против опыта (лог. шкала)."""
    # данные: теория vs опыт (ГэВ)
    sectors = {
        "Up": {
            "names": ["u", "c", "t"],
            "theory": [0.0177, 1.746, 172.746],
            "exp": [0.00216, 1.27, 172.76],
        },
        "Down": {
            "names": ["d", "s", "b"],
            "theory": [0.0114, 0.1146, 4.180],
            "exp": [0.00467, 0.093, 4.18],
        },
        "Lepton": {
            "names": ["e", "$\\mu$", "$\\tau$"],
            "theory": [0.00301, 0.2620, 1.7767],
            "exp": [0.000511, 0.105658, 1.77686],
        },
    }

    fig, ax = plt.subplots(figsize=(12, 6), facecolor=FC)
    x = 0
    ticks = []
    labels = []
    colors = {"Up": C_PHYS, "Down": C_GROUP, "Lepton": C_TOPO}

    for sec, d in sectors.items():
        for i in range(3):
            ax.bar(x - 0.18, d["exp"][i], width=0.34,
                   color=C_GREY, alpha=0.75, label="опыт" if x == 0 else None)
            ax.bar(x + 0.18, d["theory"][i], width=0.34,
                   color=colors[sec], alpha=0.85,
                   label="модель" if x == 0 else None)
            ticks.append(x)
            labels.append(d["names"][i])
            x += 1
        x += 0.5  # зазор между секторами

    ax.set_yscale("log")
    ax.set_ylabel("Масса, ГэВ (лог. шкала)", fontsize=12)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylim(1e-4, 1e3)
    ax.grid(axis="y", alpha=0.25, which="both")
    ax.legend(fontsize=11, loc="upper left", framealpha=0.9)

    ax.set_title("Иерархия масс фермионов: 5 порядков величины\n"
                 "(3-е поколение — калибровка, 1–2 — предсказание)",
                 fontsize=13.5, fontweight="bold")
    ax.text(0.99, 0.02,
            "третье поколение совпадает точно; лёгкие — в факторе 2–8",
            transform=ax.transAxes, ha="right", fontsize=10,
            color=C_GREY, style="italic")
    save(fig, "fermion_masses")


# ═══════════════════════════════════════════════════════════════════════════
# 5. СВЕРКА ТОПОНИЯ
# ═══════════════════════════════════════════════════════════════════════════
def draw_toponium() -> None:
    """Сверка топония: масса, ширина, сечение против CMS/ATLAS/NRQCD."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), facecolor=FC)

    # ─── масса ───
    ax = axes[0]
    ax.barh([0], [343.54], height=0.45, color=C_PHYS, alpha=0.85,
            label="модель")
    ax.errorbar([343], [0], xerr=[[0], [0]], fmt="o", color=C_EXP,
                markersize=10, capsize=5, label="CMS/ATLAS")
    ax.set_xlim(335, 355)
    ax.set_yticks([])
    ax.set_xlabel("Масса, ГэВ", fontsize=11)
    ax.set_title("Масса: 0.16 %", fontsize=12.5, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    # ─── ширина ───
    ax = axes[1]
    ax.barh([0], [2.8463], height=0.45, color=C_PHYS, alpha=0.85,
            label="модель")
    ax.errorbar([2.8], [0], xerr=[[0], [0]], fmt="o", color=C_EXP,
                markersize=10, capsize=5, label="ATLAS")
    ax.set_xlim(2.5, 3.2)
    ax.set_yticks([])
    ax.set_xlabel("Ширина, ГэВ", fontsize=11)
    ax.set_title("Ширина: 1.65 %", fontsize=12.5, fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    # ─── сечение ───
    ax = axes[2]
    vals = [4.54, 6.43, 8.8, 9.3]
    labs = ["модель\n(резонанс)", "NRQCD\n(+континуум)", "CMS", "ATLAS"]
    cols = [C_PHYS, C_DEF, C_EXP, C_EXP]
    bars = ax.bar(range(4), vals, color=cols, alpha=0.85)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("Сечение, пб", fontsize=11)
    ax.set_title("Сечение: неполно", fontsize=12.5, fontweight="bold")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:g}",
                ha="center", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 11)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Топоний: 2 из 3 величин подтверждены двумя экспериментами",
                 fontsize=14, fontweight="bold", y=1.04)
    fig.tight_layout()
    save(fig, "toponium_compare")


# ═══════════════════════════════════════════════════════════════════════════
# 6. ЛЕСТНИЦА МАСШТАБОВ
# ═══════════════════════════════════════════════════════════════════════════
def draw_scales() -> None:
    """Лестница масштабов: от массы электрона до планковской (лог. шкала)."""
    fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=FC)

    # все в ГэВ
    items = [
        ("$m_e$", 0.000511, C_GREY),
        ("$m_\\mu$", 0.1057, C_GREY),
        ("$m_\\tau$", 1.777, C_GREY),
        ("$M_W$", 80.377, C_AXIOM),
        ("$V_{20}^{\\rm SU(20)}$", 19.29, C_PHYS),
        ("$M_{\\rm SUSY}$", 3693.3, C_PHYS),
        ("$M_{26}$", 3467600, C_DEF),
        ("$M_{58}$", 6.57e11, C_TOPO),
        ("$M_{\\rm Pl}$", 1.22e19, C_GREY),
    ]

    for i, (name, val, col) in enumerate(items):
        y = i
        ax.barh(y, val, height=0.55, color=col, alpha=0.75)
        ax.text(val * 1.6, y, f"{val:.3g} ГэВ", va="center", fontsize=10,
                color="#37474F")
        ax.text(1e-4, y, name, va="center", ha="left", fontsize=11,
                fontweight="bold", color=col)

    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1e21)
    ax.set_ylim(-0.7, len(items) - 0.3)
    ax.set_yticks([])
    ax.set_xlabel("Энергия, ГэВ (логарифмическая шкала)", fontsize=12)
    ax.grid(axis="x", alpha=0.25, which="major")
    ax.set_title("Лестница масштабов: от массы электрона до планковской",
                 fontsize=14, fontweight="bold")

    # пометки
    ax.axvspan(1e-4, 1e2, color=C_AXIOM, alpha=0.05)
    ax.axvspan(1e2, 1e6, color=C_PHYS, alpha=0.06)
    ax.axvspan(1e6, 1e21, color=C_DEF, alpha=0.05)
    ax.text(1e-3, len(items) - 0.55, "измерено", fontsize=9,
            color=C_GREY, style="italic")
    ax.text(1e3, len(items) - 0.55, "предсказано", fontsize=9,
            color=C_PHYS, style="italic")
    ax.text(1e8, len(items) - 0.55, "открыто", fontsize=9,
            color=C_DEF, style="italic")
    save(fig, "scales_ladder")


# ═══════════════════════════════════════════════════════════════════════════
# 7. БЕГ КОНСТАНТ
# ═══════════════════════════════════════════════════════════════════════════
def draw_running() -> None:
    """Коэффициенты бега B_i, выведенные из c2 = 101."""
    fig, ax = plt.subplots(figsize=(11, 5.6), facecolor=FC)

    # B_i из c2=101
    B = [197 / 6, -101 / 6, -126 / 6]
    names = ["$B_1$", "$B_2$", "$B_3$"]
    colors = [C_PHYS, C_GROUP, C_TOPO]

    x = np.arange(3)
    bars = ax.bar(x, B, color=colors, alpha=0.85, width=0.55)
    for b, v in zip(bars, B):
        y = v + (1.2 if v > 0 else -2.2)
        ax.text(b.get_x() + b.get_width() / 2, y, f"{v:.3f}",
                ha="center", fontsize=11, fontweight="bold")
    ax.axhline(0, color="#263238", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=14)
    ax.set_ylabel("$B_i$", fontsize=13)
    ax.set_ylim(-26, 40)

    ax.set_title("Коэффициенты бега $B_i$ из топологии ($c_2=101$)",
                 fontsize=14, fontweight="bold")
    ax.text(0.5, 0.03,
            "$B_1=(2c_2-5)/6$,  $B_2=-c_2/6$,  $B_3=-(c_2+25)/6$",
            transform=ax.transAxes, ha="center", fontsize=11,
            color=C_GREY)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "running_couplings")


# ═══════════════════════════════════════════════════════════════════════════
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("генерация визуализаций:")
    draw_chain()
    draw_betti()
    draw_membrane()
    draw_masses()
    draw_toponium()
    draw_scales()
    draw_running()
    print(f"\nвсего рисунков: {len(list(OUT.glob('*.png')))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
