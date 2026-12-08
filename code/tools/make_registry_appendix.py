#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_registry_appendix.py — сгенерировать приложение с реестром величин.

Берёт REGISTRY из omega4.constants и создаёт LaTeX-таблицу со всеми
величинами: символ, имя, значение, статус.

Все Unicode-символы и специальные LaTeX-символы преобразуются,
чтобы файл гарантированно компилировался.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "monograph" / "v81" / "C_registry.tex"

sys.path.insert(0, str(ROOT))

ORDER = {"AXIOM": 0, "DEFINITION": 1, "PROVEN": 2, "PROVEN_COND": 3,
         "STRONG": 4, "CANDIDATE": 5, "OPEN": 6, "REFUTED": 7, "METAPHOR": 8}

# ─── преобразование Unicode в LaTeX ───
UNICODE_MAP = {
    "α": r"$\alpha$", "β": r"$\beta$", "χ": r"$\chi$",
    "γ": r"$\gamma$", "δ": r"$\delta$", "ε": r"$\varepsilon$",
    "μ": r"$\mu$", "τ": r"$\tau$", "π": r"$\pi$", "θ": r"$\theta$",
    "Σ": r"$\Sigma$", "Δ": r"$\Delta$", "Φ": r"$\Phi$", "Ω": r"$\Omega$",
    "⁻¹": r"$^{-1}$", "⁻²": r"$^{-2}$",
    "⁰": r"$^0$", "¹": r"$^1$", "²": r"$^2$", "³": r"$^3$",
    "⁴": r"$^4$", "⁵": r"$^5$", "⁶": r"$^6$", "⁷": r"$^7$",
    "₀": r"$_0$", "₁": r"$_1$", "₂": r"$_2$", "₃": r"$_3$",
    "₄": r"$_4$", "₅": r"$_5$", "₆": r"$_6$", "₇": r"$_7$",
    "₈": r"$_8$", "₉": r"$_9$",
    "✓": r"\checkmark", "✗": r"$\times$",
    "−": r"$-$", "·": r"$\cdot$", "×": r"$\times$",
    "→": r"$\to$", "⇒": r"$\Rightarrow$", "←": r"$\leftarrow$",
    "—": "---", "–": "--",
    "≈": r"$\approx$", "≠": r"$\neq$",
    "±": r"$\pm$", "∞": r"$\infty$",
    "⊕": r"$\oplus$", "⊗": r"$\otimes$",
    "∫": r"$\int$", "≡": r"$\equiv$", "∼": r"$\sim$",
}

# символы, опасные вне math-режима
TEXT_ESCAPES = {
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
}


def latexify(text) -> str:
    """Заменить Unicode-символы на LaTeX-эквиваленты."""
    s = str(text)
    for uni, tex in UNICODE_MAP.items():
        s = s.replace(uni, tex)
    # остатки не-ASCII (кроме кириллицы) убираем
    out = []
    for ch in s:
        if ord(ch) < 128 or 0x0400 <= ord(ch) <= 0x04FF:
            out.append(ch)
        else:
            out.append("")
    return "".join(out)


def escape_text(s: str) -> str:
    """Экранировать LaTeX-специальные символы ВНЕ math-режима.

    Строка разбивается по $: чётные куски — вне math, нечётные — внутри.
    """
    parts = s.split("$")
    for i in range(0, len(parts), 2):
        for ch, rep in TEXT_ESCAPES.items():
            parts[i] = parts[i].replace(ch, rep)
    return "$".join(parts)


def escape_name(s: str) -> str:
    """Экранировать имя и разрешить переносы после _ / (.

    Без этого длинные внутренние имена (cat_L3_S_eff/...) вылезают
    за границу колонки: LaTeX не переносит слово без пробелов.
    """
    parts = s.split("$")
    for i in range(0, len(parts), 2):
        t = parts[i]
        for ch, rep in TEXT_ESCAPES.items():
            t = t.replace(ch, rep)
        # разрешаем перенос
        t = t.replace("_", r"_\allowbreak{}")
        t = t.replace("/", r"/\allowbreak{}")
        t = t.replace("(", r"(\allowbreak{}")
        parts[i] = t
    return "$".join(parts)


def fmt_number(v) -> str:
    """Отформатировать число."""
    if isinstance(v, float):
        if v == 0:
            return "0"
        if abs(v) >= 1e5 or abs(v) < 1e-3:
            mant, exp = f"{v:.4e}".split("e")
            return f"${mant}\\cdot10^{{{int(exp)}}}$"
        return f"${v:.6g}$"
    return escape_text(latexify(v))


TEX_HEAD = r"""% ============================================================================
% ПРИЛОЖЕНИЕ C. ПОЛНЫЙ РЕЕСТР ВЕЛИЧИН МОДЕЛИ
% ============================================================================
%
% Сгенерировано автоматически: tools/make_registry_appendix.py
% Источник: omega4.constants.REGISTRY
%
% Это справочник. Здесь перечислены все величины модели с их
% статусами. По нему можно проверить, что модель содержит
% и насколько можно доверять каждому числу.

\chapter{Полный реестр величин}
\label{app:registry}

\section{Как читать реестр}

Каждая величина имеет:
\begin{itemize}
    \item \textbf{символ} — обозначение в тексте;
    \item \textbf{имя} — внутреннее имя в коде;
    \item \textbf{значение} — число;
    \item \textbf{статус} — насколько ему можно верить.
\end{itemize}

\begin{table}[htbp]
\centering
\caption{Статусы величин.}
\label{tab:registry-statuses}
\small
\begin{tabular}{@{}llp{7.5cm}@{}}
\toprule
Статус & Смысл & Что означает \\
\midrule
\status{AXIOM} & аксиома & принято без вывода \\
\status{DEFINITION} & определение & формула выбрана \\
\status{PROVEN} & доказано & топологический или арифметический факт \\
\status{PROVEN_COND} & доказано при условии & следует при данных условиях \\
\status{STRONG} & сильное согласие & численное согласие с опытом \\
\status{CANDIDATE} & кандидат & рабочая гипотеза \\
\status{OPEN} & открыто & вопрос не решён \\
\status{REFUTED} & опровергнуто & не работает \\
\bottomrule
\end{tabular}
\end{table}

\section{Реестр}

"""


def main() -> int:
    from omega4.constants import REGISTRY

    vals = list(REGISTRY)
    vals.sort(key=lambda v: (ORDER.get(v.status.name, 99), v.name))

    lines = [TEX_HEAD]
    lines.append(r"{\scriptsize")
    lines.append(r"\begin{longtable}{@{}p{5.0cm}p{4.5cm}p{4.5cm}@{}}")
    lines.append(r"\caption{Полный реестр величин модели.}\label{tab:registry-all}\\")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Символ} & \textbf{Значение} & \textbf{Статус} \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Символ} & \textbf{Значение} & \textbf{Статус} \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    lines.append(r"\bottomrule")
    lines.append(r"\endfoot")

    for v in vals:
        sym_raw = getattr(v, "symbol", "") or ""
        sym = escape_text(latexify(sym_raw)) if sym_raw else "---"
        name = escape_name(latexify(v.name))
        val = fmt_number(v.value)
        # статус печатаем как \texttt с разрешённым переносом:
        # макрос \status не даёт переноса в узкой колонке
        st_name = v.status.name.replace("_", r"\_\hspace{0pt}")
        st = f"\\texttt{{{st_name}}}"
        lines.append(f"{sym} & {val} & {st} \\\\")

    lines.append(r"\end{longtable}")
    lines.append(r"}")
    lines.append("")
    lines.append(r"\section{Распределение по статусам}")
    lines.append("")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Сколько величин в каждом статусе.}")
    lines.append(r"\label{tab:registry-counts}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{@{}lc@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Статус} & \textbf{Количество} \\")
    lines.append(r"\midrule")
    cnt = Counter(v.status.name for v in vals)
    for st, n in sorted(cnt.items(), key=lambda x: ORDER.get(x[0], 99)):
        lines.append(f"\\status{{{st}}} & {n} \\\\")
    lines.append(r"\midrule")
    lines.append(f"\\textbf{{Всего}} & \\textbf{{{len(vals)}}} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")
    lines.append(r"\begin{remark}[Зачем это приложение]")
    lines.append(r"Реестр показывает, что модель — не набор подогнанных чисел,")
    lines.append(r"а система, в которой у каждой величины есть статус.")
    lines.append(r"Читатель может проверить любое утверждение по этому списку.")
    lines.append(r"\end{remark}")
    lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"создан {OUT}")
    print(f"  величин: {len(vals)}")
    for st, n in sorted(cnt.items(), key=lambda x: ORDER.get(x[0], 99)):
        print(f"  {st}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
