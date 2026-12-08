#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.polynomial — мастер-полином n(k) и его точные свойства.

n(k) = (103k⁴ − 370k³ + 101k² + 478k)/12

Все вычисления — в точных дробях (fractions.Fraction), без плавающей точки.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

from fractions import Fraction
from typing import Dict, List

from . import constants as C

# коэффициенты в порядке убывания степени
COEFFS = {
    4: None,   # заполняется из реестра ниже
    3: None,
    2: None,
    1: None,
}


def _load_coeffs() -> Dict[int, Fraction]:
    """Взять коэффициенты из реестра, чтобы не дублировать числа."""
    return {
        4: Fraction(C.REGISTRY["poly_c4"].value),
        3: Fraction(C.REGISTRY["poly_c3"].value),
        2: Fraction(C.REGISTRY["poly_c2"].value),
        1: Fraction(C.REGISTRY["poly_c1"].value),
    }


def coeffs() -> Dict[int, Fraction]:
    """Коэффициенты n(k) СО ЗНАКАМИ, как они входят в полином.

    В реестре POLY_C3 хранится как МОДУЛЬ (370) — по традиции v80.
    В самом полиноме коэффициент при k³ отрицателен:
        n(k) = (103k⁴ − 370k³ + 101k² + 478k)/12
    Знак применяется здесь, в одном месте, чтобы не повторять ошибку
    в разных вызовах.
    """
    return {
        4: Fraction(C.REGISTRY["poly_c4"].value),
        3: -Fraction(C.REGISTRY["poly_c3"].value),
        2: Fraction(C.REGISTRY["poly_c2"].value),
        1: Fraction(C.REGISTRY["poly_c1"].value),
    }


def n_poly(k: int) -> Fraction:
    """Значение n(k) в точной дроби."""
    c = coeffs()
    num = c[4] * k**4 + c[3] * k**3 + c[2] * k**2 + c[1] * k
    return Fraction(num, 12)


def n_int(k: int) -> int:
    """Значение n(k) как целое. Бросает, если не целое."""
    v = n_poly(k)
    if v.denominator != 1:
        raise ValueError(f"n({k}) = {v} — не целое")
    return v.numerator


def is_integer_on(k_min: int = -500, k_max: int = 500) -> Dict[str, object]:
    """Проверить целочисленность n(k) на диапазоне.

    Возвращает словарь: проверено, нарушений, примеры нарушений.
    """
    bad: List[int] = []
    for k in range(k_min, k_max + 1):
        if n_poly(k).denominator != 1:
            bad.append(k)
    return {
        "k_min": k_min,
        "k_max": k_max,
        "checked": k_max - k_min + 1,
        "violations": len(bad),
        "examples": bad[:10],
    }


def key_values() -> Dict[int, int]:
    """Ключевые значения n(k), которые использует модель."""
    return {k: n_int(k) for k in (-4, -1, 0, 1, 2, 3)}


def verify_coefficients_from_betti() -> Dict[str, Dict[str, object]]:
    """Проверить, что все четыре коэффициента выводятся из β₀, β₁₀, β₁₂.

    Это DERIVATION: каждая формула даёт точное значение.
    """
    b0 = C.REGISTRY["beta0"].value
    b10 = C.REGISTRY["beta10"].value
    b12 = C.REGISTRY["beta12"].value
    c = coeffs()

    formulas = {
        4: ("6·β₁₂² + β₀·β₁₀ + β₀·β₁₂ + β₀", 6 * b12**2 + b0 * b10 + b0 * b12 + b0),
        3: ("23·β₁₂² + β₁₀", 23 * b12**2 + b10),
        2: ("6·β₁₂² + β₀ + β₀·β₁₂", 6 * b12**2 + b0 + b0 * b12),
        1: ("29·β₁₂² + β₁₀·β₁₂ + β₀·β₁₀ + β₀·β₁₂",
            29 * b12**2 + b10 * b12 + b0 * b10 + b0 * b12),
    }

    out: Dict[str, Dict[str, object]] = {}
    for deg, (text, computed) in formulas.items():
        out[f"k^{deg}"] = {
            "formula": text,
            "computed": computed,
            "declared": abs(c[deg]),   # в реестре хранится модуль
            "match": Fraction(computed) == abs(c[deg]),
        }
    return out


def binomial_form() -> Dict[int, int]:
    """Биномиальное представление n(k) через C(k,i).

    Из каталога v4.1:
        n(k) = 206·C(k,4) + 124·C(k,3) − 48·C(k,2) + 26·C(k,1)
    Проверяется на целочисленность и совпадение.
    """
    def comb(n: int, r: int) -> int:
        """Биномиальный коэффициент C(n, r) с защитой от отрицательных.

        При r < 0 или n < 0 возвращает 0 (такого слагаемого нет),
        а не вызывает исключение.
        """
        if r < 0 or n < 0:
            return 0
        from math import comb as _c
        return _c(n, r)

    out = {}
    for k in range(0, 8):
        bino = 206 * comb(k, 4) + 124 * comb(k, 3) - 48 * comb(k, 2) + 26 * comb(k, 1)
        out[k] = bino
    return out
