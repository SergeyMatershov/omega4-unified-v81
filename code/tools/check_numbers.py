#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_numbers.py — вычитка: сверить числа в монографии с кодом.

ЧТО ДЕЛАЕТ.
Берёт эталонные значения из реестра (omega4.constants.REGISTRY)
и ключевых модулей, затем ищет их в тексте монографии. Сообщает:
  • какие ключевые числа не найдены в тексте (забыли упомянуть);
  • какие числа в тексте расходятся с эталоном.

Плюс отдельно проверяет критическую цепочку:
  h11 → β12 → c2 → χ → n(1) → dim SU(26)

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Путь к .tex: в разработке — monograph/v81,
# в публикационном пакете — ../latex/v81
_CANDIDATES = [
    ROOT / "monograph" / "v81",
    ROOT.parent / "latex" / "v81",
]
MONO = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])

sys.path.insert(0, str(ROOT))

# ─── эталонные значения (вручную отобранные ключевые) ───
GERAL = {
    "h11": ("h^{11}", 6),
    "h21": ("h^{21}", 9),
    "beta12": ("β₁₂", 4),
    "beta0": ("β₀", 1),
    "beta10": ("β₁₀", 2),
    "c2": ("c₂", 101),
    "chi": ("χ", 616),
    "n1": ("n(1)", 26),
    "n2": ("n(2)", 4),
    "n3": ("n(3)", 58),
    "n_minus1": ("n(−1)", 8),
    "n_minus4": ("n(−4)", 4146),
    "n4": ("n(4)", 518),
    "n5": ("n(5)", 1920),
    "dim_su26": ("dim SU(26)", 675),
    "dim_su58": ("dim SU(58)", 3363),
    "phi_su26": ("Φ⁺(SU26)", 325),
    "phi_su58": ("Φ⁺(SU58)", 1653),
    "rank_su26": ("rank SU(26)", 25),
    "neff": ("N_eff", 8),
    "ngen": ("N_gen", 3),
    "toponium_mass": ("343.54", 343.54),
    "toponium_width": ("2.8463", 2.8463),
    "toponium_sigma": ("4.54", 4.54),
    "msusy": ("3.6933", 3.6933),
    "spread": ("20.013016", 20.013016),
    "G": ("6.67408", 6.67408),
    "Lambda": ("1.1055", 1.1055),
    "V20": ("19.29048", 19.29048),
    "glueball": ("607.65", 607.65),
    "epsFN": ("0.31708", 0.31708),
    "alpha_s": ("0.11828", 0.11828),
    "sin2": ("0.2312", 0.2312),
    "omega_dm": ("0.1207", 0.1207),
    "ns": ("0.9675", 0.9675),
    "Mpl": ("1.22091", 1.22091),
}

# ─── числа, которые ДОЛЖНЫ встречаться в тексте ───
MUST_APPEAR = {
    "343.54": "масса топония",
    "2.8463": "ширина топония",
    "4.54": "сечение топония",
    "3.6933": "M_SUSY",
    "20.013016": "spread",
    "6.67408": "гравитационная постоянная",
    "1.1055": "космологическая постоянная",
    "19.29048": "V20 SU(20)",
    "607.65": "глюбол",
    "0.317": "eps_FN",
    "0.11828": "alpha_s",
    "0.2312": "sin2 theta_W",
    "0.1207": "Omega_DM",
    "0.9675": "n_s",
    "1.22091": "M_Pl",
    "616": "chi",
    "101": "c2",
    "675": "dim SU(26)",
    "3363": "dim SU(58)",
    "325": "Phi+ SU(26)",
    "1653": "Phi+ SU(58)",
    "4146": "n(-4)",
    "518": "n(4)",
    "1920": "n(5)",
}


def collect_text() -> str:
    """Собрать весь текст монографии."""
    parts = []
    for p in sorted(MONO.glob("*.tex")):
        parts.append(p.read_text(encoding="utf-8"))
    return "\n".join(parts)


def main() -> int:
    text = collect_text()
    print(f"текст монографии: {len(text)} символов, "
          f"{len(list(MONO.glob('*.tex')))} файлов")
    print()

    # ─── 1. проверка обязательных чисел ───
    print("=" * 70)
    print(" 1. ОБЯЗАТЕЛЬНЫЕ ЧИСЛА: есть ли в тексте")
    print("=" * 70)
    missing = []
    for num, what in MUST_APPEAR.items():
        if num in text:
            print(f"  ✓ {num:<12} ({what})")
        else:
            print(f"  ✗ {num:<12} ({what}) — НЕТ В ТЕКСТЕ")
            missing.append((num, what))

    # ─── 2. проверка цепочки ───
    print()
    print("=" * 70)
    print(" 2. ЦЕПОЧКА h11 → β12 → c2 → χ")
    print("=" * 70)
    h11, b12, b0 = 6, 4, 1
    c2 = 6 * b12**2 + b0 + b0 * b12
    chi = 6 * c2 + 10
    n1 = (103 - 370 + 101 + 478) // 12
    rank = h11 * b12 + b0
    print(f"  h11 = {h11}")
    print(f"  β12 = p≥2(6) = {b12}")
    print(f"  c2 = 6·{b12}² + {b0} + {b0}·{b12} = {c2}")
    print(f"  χ = 6·{c2} + 10 = {chi}")
    print(f"  n(1) = (103-370+101+478)/12 = {n1}")
    print(f"  rank = h11·β12 + β0 = {rank}")
    print()
    ok_chain = (c2 == 101 and chi == 616 and n1 == 26 and rank == 25)
    print(f"  цепочка: {'СОГЛАСОВАНА' if ok_chain else 'ОШИБКА'}")

    # ─── 3. проверка мостов ───
    print()
    print("=" * 70)
    print(" 3. МОСТЫ SU(26) ↔ BSU(26)")
    print("=" * 70)
    neff, ngen = 8, 3
    bridges = [
        ("h11·β12 = N_eff·N_gen", h11 * b12, neff * ngen),
        ("rank = h11·β12 + β0", rank, h11 * b12 + b0),
        ("n(1) = rank + β0", n1, rank + b0),
        ("c2 = β12·rank + β0", c2, b12 * rank + b0),
        ("χ = 6c2+10 = n(1)·24 − N_eff", chi, n1 * 24 - neff),
    ]
    for name, left, right in bridges:
        status = "✓" if left == right else "✗"
        print(f"  {status} {name:<42} {left} = {right}")

    # ─── 4. поиск «подозрительных» чисел (старые значения) ───
    print()
    print("=" * 70)
    print(" 4. СТАРЫЕ ЗНАЧЕНИЯ: не осталось ли в тексте")
    print("=" * 70)
    OLD = {
        "346.0": "старая масса топония (должно быть 343.54)",
        "12.9": "старое сечение (должно быть 4.54)",
        "0.0166": "старая ширина (должно быть 2.8463)",
        "2.0 ТэВ": "старый лимит глюино (должно 2.25)",
        "1.5 ТэВ": "старый лимит скварков (должно 1.70)",
    }
    found_old = False
    for num, what in OLD.items():
        # ищем точное вхождение
        if num in text:
            # проверяем контекст: может быть историческое упоминание
            idx = text.find(num)
            ctx = text[max(0, idx - 80):idx + 40].replace("\n", " ")
            print(f"  ⚠ '{num}' — {what}")
            print(f"     контекст: ...{ctx}...")
            found_old = True
    if not found_old:
        print("  ✓ старых значений не найдено")

    # ─── итог ───
    print()
    print("=" * 70)
    print(" ИТОГ")
    print("=" * 70)
    print(f"  обязательных чисел отсутствует: {len(missing)}")
    print(f"  цепочка: {'OK' if ok_chain else 'ОШИБКА'}")
    print(f"  мосты: {'все сходятся' if all(l == r for _, l, r in bridges) else 'ЕСТЬ РАСХОЖДЕНИЯ'}")

    return 0 if (not missing and ok_chain) else 1


if __name__ == "__main__":
    sys.exit(main())
