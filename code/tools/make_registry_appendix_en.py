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
OUT = ROOT / "monograph" / "v81_en" / "C_registry.tex"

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
% APPENDIX C. COMPLETE REGISTRY OF MODEL QUANTITIES
% ============================================================================
%
% Generated automatically: tools/make_registry_appendix_en.py
% Source: omega4.constants.REGISTRY
%
% A reference. All quantities of the model are listed with their
% statuses. It allows one to check what the model contains and how far
% each number can be trusted.

\chapter{Complete registry of quantities}
\label{app:registry}

\section{How to read the registry}

Every quantity has:
\begin{itemize}
    \item \textbf{symbol} — its designation in the text;
    \item \textbf{value} — the number;
    \item \textbf{status} — how far it can be trusted.
\end{itemize}

\begin{table}[htbp]
\centering
\caption{Statuses of quantities.}
\label{tab:registry-statuses}
\small
\begin{tabular}{@{}llp{7.5cm}@{}}
\toprule
Status & Meaning & What it means \\
\midrule
\status{AXIOM} & axiom & accepted without derivation \\
\status{DEFINITION} & definition & formula is chosen \\
\status{PROVEN} & proven & topological or arithmetic fact \\
\status{PROVEN_COND} & proven under condition & follows under given conditions \\
\status{STRONG} & strong agreement & numerical agreement with experiment \\
\status{CANDIDATE} & candidate & working hypothesis \\
\status{OPEN} & open & question unresolved \\
\status{REFUTED} & refuted & does not work \\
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
    lines.append(r"\section{Distribution by status}")
    lines.append("")
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{How many quantities in each status.}")
    lines.append(r"\label{tab:registry-counts}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{@{}lc@{}}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Status} & \textbf{Count} \\")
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
    lines.append(r"\begin{remark}[Why this appendix]")
    lines.append(r"The registry shows that the model is a system in which")
    lines.append(r"every quantity has a status, rather than a set of fitted")
    lines.append(r"numbers. The reader may check any statement against this list.")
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
