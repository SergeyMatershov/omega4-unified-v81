#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_registry_appendix_en.py — generate the registry appendix (English).

Takes REGISTRY from omega4.constants and produces a LaTeX table with all
quantities: symbol, value, status. All Unicode symbols are converted to
LaTeX so the file compiles.

Author:     Sergey V. Matershov
ORCID:     0009-0009-0641-1357
Licence:   CC BY-NC-ND 4.0
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "monograph" / "v81_zh" / "C_registry.tex"

sys.path.insert(0, str(ROOT))

ORDER = {"AXIOM": 0, "DEFINITION": 1, "PROVEN": 2, "PROVEN_COND": 3,
         "STRONG": 4, "CANDIDATE": 5, "OPEN": 6, "REFUTED": 7, "METAPHOR": 8}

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

TEXT_ESCAPES = {
    "_": r"\_",
    "^": r"\textasciicircum{}",
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
}


def latexify(text) -> str:
    s = str(text)
    for uni, tex in UNICODE_MAP.items():
        s = s.replace(uni, tex)
    out = []
    for ch in s:
        # English edition: drop Cyrillic entirely (symbols that are
        # internal Russian names become empty)
        if ord(ch) < 128:
            out.append(ch)
        else:
            out.append("")
    return "".join(out)


def escape_text(s: str) -> str:
    parts = s.split("$")
    for i in range(0, len(parts), 2):
        for ch, rep in TEXT_ESCAPES.items():
            parts[i] = parts[i].replace(ch, rep)
    return "$".join(parts)


def fmt_number(v) -> str:
    if isinstance(v, float):
        if v == 0:
            return "0"
        if abs(v) >= 1e5 or abs(v) < 1e-3:
            mant, exp = f"{v:.4e}".split("e")
            return f"${mant}\\cdot10^{{{int(exp)}}}$"
        return f"${v:.6g}$"
    return escape_text(latexify(v))


TEX_HEAD = r"""% ============================================================================
% 附录 C  模型量的完整登记表
% ============================================================================
%
% 自动生成：tools/make_registry_appendix_zh.py
% Source: omega4.constants.REGISTRY
%
% A reference. All quantities of the model are listed with their
% statuses. It allows one to check what the model contains and how far
% each number can be trusted.

\chapter{模型量的完整登记表}
\label{app:registry}

\section{如何阅读登记表}

每个量都有：
\begin{itemize}
    \item \textbf{符号}——在文中的记号；
    \item \textbf{数值}——数字；
    \item \textbf{状态}——可以相信到什么程度。
\end{itemize}

\begin{table}[htbp]
\centering
\caption{Statuses of quantities.}
\label{tab:registry-statuses}
\small
\begin{tabular}{@{}llp{7.5cm}@{}}
\toprule
状态 & 含义 & 说明 \\
\midrule
\status{AXIOM} & axiom（公理） & 未经导出即接受 \\
\status{DEFINITION} & definition（定义） & 公式是选定的 \\
\status{PROVEN} & proven（已证明） & 拓扑或算术事实 \\
\status{PROVEN_COND} & proven under condition（条件证明） & 在给定条件下成立 \\
\status{STRONG} & strong agreement（强一致） & 与实验数值一致 \\
\status{CANDIDATE} & candidate（候选） & 工作假设 \\
\status{OPEN} & open（未解决） & 问题未解决 \\
\status{REFUTED} & refuted（已被否证） & 不成立 \\
\bottomrule
\end{tabular}
\end{table}

\section{Registry}

"""


def main() -> int:
    from omega4.constants import REGISTRY

    vals = list(REGISTRY)
    vals.sort(key=lambda v: (ORDER.get(v.status.name, 99), v.name))

    lines = [TEX_HEAD]
    lines.append(r"{\scriptsize")
    lines.append(r"\begin{longtable}{@{}p{5.0cm}p{4.5cm}p{4.5cm}@{}}")
    lines.append(r"\caption{Complete registry of model quantities.}\label{tab:registry-all}\\")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Symbol} & \textbf{Value} & \textbf{Status} \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Symbol} & \textbf{Value} & \textbf{Status} \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    lines.append(r"\bottomrule")
    lines.append(r"\endfoot")

    for v in vals:
        sym_raw = getattr(v, "symbol", "") or ""
        sym = escape_text(latexify(sym_raw)) if sym_raw else "---"
        val = fmt_number(v.value)
        st_name = v.status.name.replace("_", r"\_\hspace{0pt}")
        st = f"\\texttt{{{st_name}}}"
        lines.append(f"{sym} & {val} & {st} \\\\")

    lines.append(r"\end{longtable}")
    lines.append(r"}")
    lines.append("")
    lines.append(r"\section{按状态分布}")
    lines.append("")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{每种状态有多少个量。}")
    lines.append(r"\label{tab:registry-counts}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{@{}lc@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{状态} & \textbf{数量} \\")
    lines.append(r"\midrule")
    cnt = Counter(v.status.name for v in vals)
    for st, n in sorted(cnt.items(), key=lambda x: ORDER.get(x[0], 99)):
        lines.append(f"\\status{{{st}}} & {n} \\\\")
    lines.append(r"\midrule")
    lines.append(f"\\textbf{{Total}} & \\textbf{{{len(vals)}}} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")
    lines.append(r"\begin{remark}[为什么要有这个附录]")
    lines.append(r"登记表表明，模型是一个系统，其中")
    lines.append(r"每个量都有状态，而不是一组拟合的")
    lines.append(r"数字。读者可以对照此表核查任何论断。")
    lines.append(r"\end{remark}")
    lines.append("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"created {OUT}")
    print(f"  quantities: {len(vals)}")
    for st, n in sorted(cnt.items(), key=lambda x: ORDER.get(x[0], 99)):
        print(f"  {st}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
