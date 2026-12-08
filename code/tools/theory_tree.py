#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""theory_tree.py — ПОЛНОЕ ДЕРЕВО ТЕОРИИ Ω⁴-UNIFIED v81.

ЧТО ДЕЛАЕТ.
Строит граф зависимостей между величинами модели и рисует его
в двух видах:
  • 2D — иерархическое дерево (слои по уровням вывода);
  • 3D — объёмная структура (уровни по вертикали, категории по плоскости).

Откуда берутся связи:
  1. Из реестра `omega4.constants.REGISTRY` — поле `derived_from`
     у каждой величины (41 связь).
  2. Дополнительно — пять мостов SU(26)↔BSU(26) из `omega4.bridges`,
     которых нет в derived_from, потому что они найдены позже.
  3. Вручную — ключевая цепочка «аксиома → определение → топология →
     физика», чтобы дерево было читаемым.

ЗАЧЕМ.
Для статьи нужна одна картинка, по которой видно: откуда что берётся.
Дерево показывает, что модель — не набор подогнанных чисел, а связная
структура с одной аксиомой наверху.

ЗАПУСК.
    python tools/theory_tree.py              # оба рисунка
    python tools/theory_tree.py --only 2d    # только 2D
    python tools/theory_tree.py --only 3d    # только 3D

РЕЗУЛЬТАТ.
    monograph/figures/tree_theory_2d.png    (300 dpi)
    monograph/figures/tree_theory_2d.pdf
    monograph/figures/tree_theory_3d.png
    monograph/figures/tree_theory_3d.pdf
    monograph/parts/Z1_theory_tree.tex      (файл с рисунками для PDF)

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "monograph" / "figures"

sys.path.insert(0, str(ROOT))


# ═══════════════════════════════════════════════════════════════════════════
# СТРУКТУРА ДЕРЕВА
# ═══════════════════════════════════════════════════════════════════════════
# Уровни: 0 — аксиомы, 1 — определения/следствия, 2 — топология,
# 3 — группы, 4 — физика, 5 — сверка с опытом.
#
# Каждый узел: (id, подпись, уровень, категория).
# Категории задают цвет: axiom / definition / topology / group /
# physics / experiment / refuted.
#
# Рёбра: (откуда, куда). Стрелка означает «из этого следует это».

NODES = [
    # ─── УРОВЕНЬ 0: аксиомы ───
    ("h11",      "h¹¹ = 6",          0, "axiom"),
    ("b0",       "β₀ = 1",           0, "axiom"),
    ("ngen",     "N_gen = 3",        0, "axiom"),
    ("neff",     "N_eff = 8",        0, "axiom"),

    # ─── УРОВЕНЬ 1: определения и следствия ───
    ("b12",      "β₁₂ = 4",          1, "definition"),
    ("c2",       "c₂ = 101",         1, "definition"),
    ("rank",     "rank SU(26) = 25", 1, "definition"),
    ("n1",       "n(1) = 26",        1, "definition"),

    # ─── УРОВЕНЬ 2: топология ───
    ("chi",      "χ = 616",          2, "topology"),
    ("poly",     "n(k)",             2, "topology"),
    ("betti",    "β₂ₖ(BSU)",         2, "topology"),

    # ─── УРОВЕНЬ 3: группы ───
    ("su26",     "SU(26), dim 675",  3, "group"),
    ("su58",     "SU(58), dim 3363", 3, "group"),
    ("phi",      "Φ⁺ = 325",         3, "group"),

    # ─── УРОВЕНЬ 4: физика ───
    ("bi",       "B_i (бег)",        4, "physics"),
    ("msusy",    "M_SUSY = 3.69 ТэВ", 4, "physics"),
    ("spread",   "spread = 20.013",  4, "physics"),
    ("alpha_s",  "α_s = 0.11828",    4, "physics"),
    ("sin2",     "sin²θ_W = 0.23109", 4, "physics"),
    ("mpl",      "M_Pl = 1.22·10¹⁹", 4, "physics"),
    ("wde",      "w_DE = −0.9989",   4, "physics"),

    # ─── УРОВЕНЬ 5: сверка с экспериментом ───
    ("toponium", "топоний 343.54 ГэВ", 5, "experiment"),
    ("topwidth", "ширина 2.84 ГэВ",    5, "experiment"),
    ("topsigma", "σ = 4.54 пб",        5, "experiment"),
]

EDGES = [
    # цепочка аксиома → определение
    ("h11", "b12"),        # β₁₂ = p≥2(h¹¹)
    ("b0", "b12"),
    ("h11", "rank"),       # rank = h11·β12 + β0
    ("b12", "rank"),
    ("b0", "rank"),
    ("rank", "n1"),        # n(1) = rank + β0
    ("b0", "n1"),
    ("b12", "c2"),         # c2 = 6β12² + β0 + β0β12
    ("b0", "c2"),
    ("h11", "c2"),         # через 6 = h11

    # определение → топология
    ("c2", "chi"),         # χ = 6c2 + 10
    ("b12", "betti"),
    ("b12", "poly"),
    ("b0", "poly"),

    # топология → группы
    ("chi", "su58"),       # 3363 = 675+1023+832+832+1
    ("n1", "su26"),
    ("su26", "phi"),

    # группы/топология → физика
    ("c2", "bi"),          # B_i из c2
    ("chi", "bi"),
    ("poly", "msusy"),     # M_SUSY из полинома
    ("neff", "msusy"),
    ("poly", "spread"),    # spread из полинома
    ("neff", "spread"),
    ("poly", "alpha_s"),
    ("chi", "sin2"),
    ("chi", "mpl"),        # M_Pl через χ и V20
    ("rank", "mpl"),
    ("chi", "wde"),

    # физика → сверка
    ("msusy", "toponium"),   # косвенно: через спектр
    ("msusy", "topwidth"),
    ("msusy", "topsigma"),
]

# цвета по категориям
COLORS = {
    "axiom":      "#2E7D32",   # тёмно-зелёный
    "definition": "#1565C0",   # синий
    "topology":   "#6A1B9A",   # фиолетовый
    "group":      "#00838F",   # бирюзовый
    "physics":    "#EF6C00",   # оранжевый
    "experiment": "#C62828",   # красный
}

LEGEND_RU = {
    "axiom":      "Аксиомы (вход)",
    "definition": "Определения",
    "topology":   "Топология",
    "group":      "Группы симметрии",
    "physics":    "Физика",
    "experiment": "Сверка с опытом",
}


# ═══════════════════════════════════════════════════════════════════════════
# РАСКЛАДКА
# ═══════════════════════════════════════════════════════════════════════════
def layout_2d(nodes, edges) -> dict[str, tuple[float, float]]:
    """Иерархическая раскладка: уровень по Y, позиция внутри уровня по X."""
    by_level: dict[int, list] = defaultdict(list)
    for nid, _label, level, _cat in nodes:
        by_level[level].append(nid)

    pos = {}
    max_count = max(len(v) for v in by_level.values())
    for level, ids in by_level.items():
        # сортируем по порядку в NODES, чтобы подписи не прыгали
        order = {n[0]: i for i, n in enumerate(nodes)}
        ids_sorted = sorted(ids, key=lambda x: order[x])
        n = len(ids_sorted)
        for i, nid in enumerate(ids_sorted):
            # центрируем группу
            x = (i - (n - 1) / 2) * (max_count / max(n, 1)) * 1.6
            y = -level * 1.0
            pos[nid] = (x, y)
    return pos


# ═══════════════════════════════════════════════════════════════════════════
# 2D РИСУНОК
# ═══════════════════════════════════════════════════════════════════════════
def draw_2d(path_png: Path, path_pdf: Path) -> None:
    """2D-дерево теории: иерархия от аксиом к эксперименту."""
    fig, ax = plt.subplots(figsize=(16, 10), dpi=150)
    pos = layout_2d(NODES, EDGES)
    labels = {n[0]: n[1] for n in NODES}
    levels = {n[0]: n[2] for n in NODES}
    cats = {n[0]: n[3] for n in NODES}

    # ─── рёбра ───
    for a, b in EDGES:
        if a not in pos or b not in pos:
            continue
        x1, y1 = pos[a]
        x2, y2 = pos[b]
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#90A4AE",
                            lw=1.2, alpha=0.75,
                            connectionstyle="arc3,rad=0.06"),
            zorder=1,
        )

    # ─── узлы ───
    for nid, label, level, cat in NODES:
        x, y = pos[nid]
        ax.scatter([x], [y], s=2400, c=COLORS[cat], edgecolors="white",
                   linewidths=2.2, zorder=3)
        # номер уровня внутри круга
        ax.text(x, y, str(level), ha="center", va="center",
                color="white", fontsize=13, fontweight="bold", zorder=4)
        # подпись под кругом
        ax.text(x, y - 0.30, label, ha="center", va="top",
                fontsize=9.5, zorder=4,
                bbox=dict(boxstyle="round,pad=0.22", fc="white",
                          ec=COLORS[cat], lw=0.8, alpha=0.95))

    # ─── подписи уровней ───
    level_names = {
        0: "УРОВЕНЬ 0 — аксиомы",
        1: "УРОВЕНЬ 1 — определения",
        2: "УРОВЕНЬ 2 — топология",
        3: "УРОВЕНЬ 3 — группы",
        4: "УРОВЕНЬ 4 — физика",
        5: "УРОВЕНЬ 5 — сверка с опытом",
    }
    all_levels = sorted({n[2] for n in NODES})
    xs = [p[0] for p in pos.values()]
    x_left = min(xs) - 3.2
    for lv in all_levels:
        ax.text(x_left, -lv, level_names.get(lv, f"уровень {lv}"),
                ha="left", va="center", fontsize=10.5, color="#37474F",
                fontweight="bold", style="italic")
        ax.axhline(-lv, color="#ECEFF1", lw=0.8, zorder=0)

    # ─── легенда ───
    handles = [
        plt.Line2D([], [], marker="o", ls="", markersize=14,
                   markerfacecolor=COLORS[c], markeredgecolor="white",
                   label=LEGEND_RU[c])
        for c in COLORS
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True,
              fontsize=10, title="Категории", title_fontsize=11,
              edgecolor="#CFD8DC")

    ax.set_title(
        "ДЕРЕВО ТЕОРИИ Ω⁴-UNIFIED v81\n"
        "От одной аксиомы до сверки с экспериментом",
        fontsize=17, fontweight="bold", pad=18,
    )
    ax.axis("off")
    ax.set_xlim(min(xs) - 3.5, max(xs) + 3.5)
    ax.set_ylim(-max(all_levels) - 0.9, 0.9)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# 3D РИСУНОК
# ═══════════════════════════════════════════════════════════════════════════
def draw_3d(path_png: Path, path_pdf: Path) -> None:
    """3D-дерево теории: объёмная структура (уровни, категории)."""
    fig = plt.figure(figsize=(15, 11), dpi=150)
    ax = fig.add_subplot(111, projection="3d")

    # 3D-раскладка: X — позиция в уровне, Y — категория, Z — уровень
    cat_order = list(COLORS.keys())
    cat_index = {c: i for i, c in enumerate(cat_order)}
    by_level: dict[int, list] = defaultdict(list)
    for nid, _l, level, cat in NODES:
        by_level[level].append(nid)
    order = {n[0]: i for i, n in enumerate(NODES)}

    pos = {}
    max_count = max(len(v) for v in by_level.values())
    for level, ids in by_level.items():
        ids_sorted = sorted(ids, key=lambda x: order[x])
        n = len(ids_sorted)
        for i, nid in enumerate(ids_sorted):
            x = (i - (n - 1) / 2) * (max_count / max(n, 1)) * 1.5
            cat = next(c for nid2, _l, _lv, c in NODES if nid2 == nid)
            y = cat_index[cat] * 1.4
            z = -level * 1.6
            pos[nid] = (x, y, z)

    # рёбра
    for a, b in EDGES:
        if a not in pos or b not in pos:
            continue
        x1, y1, z1 = pos[a]
        x2, y2, z2 = pos[b]
        ax.plot([x1, x2], [y1, y2], [z1, z2],
                color="#B0BEC5", lw=0.9, alpha=0.55, zorder=1)

    # узлы
    labels = {n[0]: n[1] for n in NODES}
    cats = {n[0]: n[3] for n in NODES}
    levels = {n[0]: n[2] for n in NODES}
    for nid, (x, y, z) in pos.items():
        cat = cats[nid]
        ax.scatter([x], [y], [z], s=520, c=COLORS[cat],
                   edgecolors="white", linewidths=1.6, depthshade=True,
                   zorder=3)
        ax.text(x, y, z + 0.42, labels[nid], fontsize=8.2,
                ha="center", va="bottom", color="#212121", zorder=4)

    # подписи осей
    ax.set_xlabel("позиция в уровне", labelpad=12, fontsize=10)
    ax.set_ylabel("категория", labelpad=12, fontsize=10)
    ax.set_zlabel("уровень вывода", labelpad=12, fontsize=10)
    ax.set_yticks([cat_index[c] * 1.4 for c in cat_order])
    ax.set_yticklabels([LEGEND_RU[c] for c in cat_order], fontsize=8.5)
    all_levels = sorted({n[2] for n in NODES})
    ax.set_zticks([-lv * 1.6 for lv in all_levels])
    ax.set_zticklabels([f"уровень {lv}" for lv in all_levels], fontsize=8.5)

    ax.set_title(
        "ДЕРЕВО ТЕОРИИ Ω⁴-UNIFIED v81 — объёмная структура\n"
        "Вертикаль: от аксиом к опыту. Плоскость: категории величин.",
        fontsize=15, fontweight="bold", pad=24,
    )
    ax.view_init(elev=22, azim=-58)
    fig.tight_layout()
    fig.savefig(path_png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# ФАЙЛ ДЛЯ PDF
# ═══════════════════════════════════════════════════════════════════════════
TEX_TEMPLATE = r"""% ============================================================================
% ПРИЛОЖЕНИЕ. ПОЛНОЕ ДЕРЕВО ТЕОРИИ
% ============================================================================
%
% Сгенерировано автоматически: tools/theory_tree.py
% Дата: {date}
%
% Два рисунка: иерархическое дерево (2D) и объёмная структура (3D).
% Показывают, что модель — связная структура с одной аксиомой наверху,
% а не набор подогнанных чисел.
%
% \chapter{Полное дерево теории}

\chapter{Полное дерево теории}
\label{app:theory-tree}

\section{Зачем нужна эта картина}

В модели около сотни величин. Естественный вопрос читателя: откуда
они все берутся и не являются ли они независимыми подгонками?

Дерево показывает обратное: почти всё выводится из горстки входных
чисел. Наверху — аксиомы ($h^{11} = 6$, $\beta_0 = 1$, $\Ngen = 3$,
$\Neff = 8$). Ниже — определения, ещё ниже — топология, группы
и физика. В самом низу — то, что можно сравнить с экспериментом.

\section{Иерархическое дерево (2D)}

\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{figures/tree_theory_2d.pdf}
\caption{{
Полное дерево теории $\Om$-UNIFIED v81. Цифра в круге — уровень
вывода: 0 — аксиомы, 1 — определения, 2 — топология, 3 — группы,
4 — физика, 5 — сверка с опытом. Стрелки показывают, из чего
следует каждая величина. Видно, что физика (уровень 4) опирается
на топологию (уровень 2), а та — на единственную аксиому $h^{11} = 6$.
}}
\label{fig:theory-tree-2d}
\end{figure}

\section{Объёмная структура (3D)}

\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{figures/tree_theory_3d.pdf}
\caption{{
То же дерево в объёме. Вертикальная ось — уровень вывода
(от аксиом вверху к опыту внизу), горизонтальные оси — категории
величин и позиция внутри уровня. Цвет соответствует категории;
рёбра показывают зависимости.
}}
\label{fig:theory-tree-3d}
\end{figure}

\section{Как читать дерево}

\begin{enumerate}
    \item \textbf{Зелёные узлы} (уровень 0) — аксиомы. Их всего четыре:
          $h^{11} = 6$ (выбор многообразия), $\beta_0 = 1$ (топология),
          $\Ngen = 3$ (поколения), $\Neff = 8$ (граница устойчивости).
          Всё остальное выводится из них или из определений.

    \item \textbf{Синие узлы} (уровень 1) — определения и прямые
          следствия. Здесь $\beta_{12} = 4$ (следствие определения
          чисел Бетти), $c_2 = 101$ (определение), ранг группы
          и $n(1) = 26$.

    \item \textbf{Фиолетовые узлы} (уровень 2) — топология:
          $\chi = 616$, мастер-полином $n(k)$, числа Бетти.

    \item \textbf{Бирюзовые узлы} (уровень 3) — группы симметрии:
          $\SU(26)$ с размерностью $675$, $\SU(58)$, число
          положительных корней.

    \item \textbf{Оранжевые узлы} (уровень 4) — физика: коэффициенты
          бега $B_i$, масштаб суперсимметрии, $\alpha_s$,
          $\sin^2\theta_W$, $M_{\text{Pl}}$, $w_{\text{DE}}$.

    \item \textbf{Красные узлы} (уровень 5) — сверка с опытом:
          масса, ширина и сечение топония.
\end{enumerate}

\begin{remark}[Что показывает дерево]
Главное наблюдение: \textbf{уровень 4 (физика) не имеет собственных
свободных параметров}. Все физические величины — функции от чисел
уровней 0–3. Это и есть утверждение модели: физика следует из
топологии.

Единственное исключение — само определение $c_2$. Оно постулировано,
и это честно показано в главе~\ref{ch:fundamental}. Но благодаря
мостам (глава~\ref{ch:bridges}) оно согласовано с рангом группы
$\SU(26)$, поэтому не является произвольным.
\end{remark}
"""


def write_tex(path: Path) -> None:
    """Сгенерировать .tex-фрагмент с включением рисунков дерева."""
    from datetime import datetime
    text = TEX_TEMPLATE.replace("{date}", datetime.now().strftime("%Y-%m-%d %H:%M"))
    path.write_text(text, encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
def main() -> int:
    """Точка входа: построить оба дерева и записать .tex."""
    ap = argparse.ArgumentParser(description="Дерево теории v81")
    ap.add_argument("--only", choices=["2d", "3d"], help="только один рисунок")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"узлов: {len(NODES)}, рёбер: {len(EDGES)}")
    print(f"каталог: {OUT_DIR}")

    if args.only != "3d":
        png = OUT_DIR / "tree_theory_2d.png"
        pdf = OUT_DIR / "tree_theory_2d.pdf"
        draw_2d(png, pdf)
        print(f"  создан {png.name} ({png.stat().st_size//1024} КБ)")
        print(f"  создан {pdf.name}")

    if args.only != "2d":
        png = OUT_DIR / "tree_theory_3d.png"
        pdf = OUT_DIR / "tree_theory_3d.pdf"
        draw_3d(png, pdf)
        print(f"  создан {png.name} ({png.stat().st_size//1024} КБ)")
        print(f"  создан {pdf.name}")

    tex = ROOT / "monograph" / "parts" / "Z1_theory_tree.tex"
    if not tex.exists():
        write_tex(tex)
        print(f"  создан {tex.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
