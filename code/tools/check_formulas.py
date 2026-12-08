#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_formulas.py — проверить все формулы монографии численно.

Явный список формул из текста, каждая проверяется вычислением.
Это надёжнее, чем парсить LaTeX регулярками.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import math
import sys

# ─── параметры модели ───
H11, H21 = 6, 9
B12, B0, B10 = 4, 1, 2
NGEN, NEFF = 3, 8
C2 = 101
CHI = 616
EPS_FN = 0.31708164503038040507502218449023411883820328741802
MW = 80.377
MEW = 246.22
GAMMA_T = 1.42
GAMMA_GG = 0.00631
PHI = (1 + math.sqrt(5)) / 2


def check(name: str, computed, expected, tol=1e-6) -> bool:
    """Проверить одно равенство."""
    try:
        ok = abs(float(computed) - float(expected)) <= tol * max(1.0, abs(float(expected)))
    except Exception:  # noqa: BLE001
        ok = computed == expected
    mark = "OK  " if ok else "FAIL"
    print(f"  [{mark}] {name}")
    if not ok:
        print(f"         вычислено {computed}, в тексте {expected}")
    return ok


def main() -> int:
    results = []
    print("=" * 72)
    print(" АРИФМЕТИКА: явные формулы из монографии")
    print("=" * 72)

    # ─── цепочка ───
    print("\nЦепочка:")
    results.append(check("c2 = 6*16 + 1 + 1*4", 6 * B12**2 + B0 + B0 * B12, C2, 0))
    results.append(check("chi = 6*101 + 10", 6 * C2 + 10, CHI, 0))
    results.append(check("n(1) = (103-370+101+478)/12",
                         (103 - 370 + 101 + 478) / 12, 26, 0))
    results.append(check("n(2) = (1648-2960+404+956)/12",
                         (103 * 16 - 370 * 8 + 101 * 4 + 478 * 2) / 12, 4, 0))
    results.append(check("n(3) = (8343-9990+909+1434)/12",
                         (103 * 81 - 370 * 27 + 101 * 9 + 478 * 3) / 12, 58, 0))
    results.append(check("n(-1) = (103+370+101-478)/12",
                         (103 + 370 + 101 - 478) / 12, 8, 0))
    results.append(check("n(4)", (103 * 256 - 370 * 64 + 101 * 16 + 478 * 4) / 12,
                         518, 0))
    results.append(check("n(5)", (103 * 625 - 370 * 125 + 101 * 25 + 478 * 5) / 12,
                         1920, 0))

    # ─── группы ───
    print("\nГруппы:")
    results.append(check("dim SU(26) = 26^2-1", 26**2 - 1, 675, 0))
    results.append(check("dim SU(58) = 58^2-1", 58**2 - 1, 3363, 0))
    results.append(check("675 = 35+399+240+1", 35 + 399 + 240 + 1, 675, 0))
    results.append(check("3363 = 675+1023+832+832+1",
                         675 + 1023 + 832 + 832 + 1, 3363, 0))
    results.append(check("Phi+(SU26) = (675-25)/2", (675 - 25) / 2, 325, 0))
    results.append(check("Phi+(SU58) = 58*57/2", 58 * 57 / 2, 1653, 0))

    # ─── B_i ───
    print("\nКоэффициенты бега:")
    results.append(check("B1 = (2*101-5)/6", (2 * C2 - 5) / 6, 197 / 6, 0))
    results.append(check("B2 = -101/6", -C2 / 6, -101 / 6, 0))
    results.append(check("B3 = -(101+25)/6", -(C2 + 25) / 6, -21.0, 0))
    corr1 = (C2 + 25 + B12) / 9
    corr2 = B12 / H11
    corr3 = 1 / (NGEN * H11)
    b1_ktp = 197 / 6 - corr1 - corr2 + corr3
    results.append(check("b1_KTP = 160/9", b1_ktp, 160 / 9, 1e-9))
    b2_ktp = -C2 / 6 + 20 + corr2 - NGEN / H11
    results.append(check("b2_KTP = 10/3", b2_ktp, 10 / 3, 1e-9))
    b3_ktp = -21.0 + 20 + corr2
    results.append(check("b3_KTP = -1/3", b3_ktp, -1 / 3, 1e-9))

    # ─── chi: пять представлений ───
    print("\nChi: пять представлений:")
    results.append(check("chi = 8*77", 8 * 77, CHI, 0))
    results.append(check("chi = 26*24-8", 26 * 24 - 8, CHI, 0))
    results.append(check("chi = 25^2-9", 25**2 - 9, CHI, 0))
    results.append(check("chi = F15+h11 = 610+6", 610 + H11, CHI, 0))
    # gcd(W(E8), chi) = 56
    W_E8 = 696729600
    g = math.gcd(W_E8, CHI)
    results.append(check("gcd(W(E8),616) = 56", g, 56, 0))
    results.append(check("11*56 = 616", 11 * 56, CHI, 0))

    # ─── V20 и масштабы ───
    print("\nМасштабы:")
    v20 = MW * H11 / 25
    results.append(check("V20 = 80.377*6/25 = 19.29048", v20, 19.29048, 1e-6))
    results.append(check("glueball = V20*63/2 = 607.65", v20 * 63 / 2, 607.65, 1e-4))
    msusy = (2 * NEFF - 1) * MEW / 1000
    results.append(check("M_SUSY = 15*246.22/1000 = 3.6933", msusy, 3.6933, 1e-4))

    # ─── M_Pl ───
    exp_arg = CHI / (12 * PHI) + 3 * math.pi / 4 - 1 / 1686.38
    mpl = v20 * 1000 * math.exp(exp_arg) / 1e19
    results.append(check("M_Pl/1e19 = 1.22091", mpl, 1.22091, 1e-5))

    # ─── spread ───
    print("\nSpread:")
    spread = 28 - NEFF + math.log(28) / 2**NEFF
    results.append(check("spread = 28-8+ln28/256 = 20.013016", spread, 20.013016, 1e-6))
    results.append(check("ln28/256 = 0.0130164", math.log(28) / 256, 0.0130164, 1e-6))

    # ─── топоний ───
    print("\nТопоний:")
    m_topo = 2 * 173 - 2425 * EPS_FN**6
    results.append(check("m_topo = 346 - 2425*eps^6 = 343.54", m_topo, 343.54, 1e-4))
    results.append(check("binding = 2425*eps^6 = 2.46", 2425 * EPS_FN**6, 2.46, 1e-2))
    width = 2 * GAMMA_T + GAMMA_GG
    results.append(check("width = 2*1.42+0.00631 = 2.8463", width, 2.8463, 1e-4))
    dev = abs(m_topo - 343) / 343 * 100
    results.append(check("mass deviation = 0.157%", dev, 0.157, 1e-2))
    dev_w = abs(width - 2.8) / 2.8 * 100
    results.append(check("width deviation = 1.65%", dev_w, 1.65, 1e-2))

    # ─── мембрана ───
    print("\nМембрана:")
    results.append(check("E0(a=8) = 64-64 = 0", 8**2 - 8**2, 0, 0))
    results.append(check("E1(a=8) = 64-49 = 15", 8**2 - 7**2, 15, 0))
    results.append(check("E2(a=8) = 64-36 = 28", 8**2 - 6**2, 28, 0))
    results.append(check("gap = 2a-1 = 15", 2 * 8 - 1, 15, 0))

    # ─── мосты ───
    print("\nМосты:")
    results.append(check("h11*B12 = Neff*Ngen", H11 * B12, NEFF * NGEN, 0))
    results.append(check("rank = h11*B12+B0", H11 * B12 + B0, 25, 0))
    results.append(check("n(1) = rank+B0", 25 + B0, 26, 0))
    results.append(check("c2 = B12*rank+B0", B12 * 25 + B0, C2, 0))
    results.append(check("6c2+10 = n(1)*24-Neff", 6 * C2 + 10, 26 * 24 - NEFF, 0))

    # ─── N_eff ───
    print("\nN_eff = 8 (шесть формул):")
    results.append(check("h11+Ngen-1", H11 + NGEN - 1, NEFF, 0))
    results.append(check("h11+2", H11 + 2, NEFF, 0))
    results.append(check("h21-1", H21 - 1, NEFF, 0))
    results.append(check("dim SU(3)", 3**2 - 1, NEFF, 0))
    results.append(check("Ngen^2-1", NGEN**2 - 1, NEFF, 0))
    results.append(check("B12+4", B12 + 4, NEFF, 0))

    # ─── итог ───
    total = len(results)
    ok = sum(results)
    print()
    print("=" * 72)
    print(f" ИТОГ: {ok}/{total} формул верны")
    if ok < total:
        print(f" ОШИБКИ: {total - ok}")
    print("=" * 72)
    return 0 if ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
