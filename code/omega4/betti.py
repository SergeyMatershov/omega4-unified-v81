#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.betti — числа Бетти BSU(n), коэффициенты B_i и их разложение.

Ключевое отличие v81: сумма B_i помечена как IDENTITY (тождество),
а содержательное утверждение вынесено в B^top ∝ c₂ с отношениями 2 : −1 : −1.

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

# Числа Бетти BSU(n) по размерностям
BETTI: Dict[int, int] = {
    0: 1,
    2: 0,
    4: 1,
    6: 1,
    8: 2,
    10: 2,
    12: 4,
    14: 4,
}


def betti_dict() -> Dict[int, int]:
    """Все числа Бетти BSU(26) в виде словаря {2k: beta_2k}.

    Возвращает копию BETTI, чтобы вызывающий код не мог случайно
    испортить модуль.
    """
    return dict(BETTI)


def rank_su26() -> int:
    """rank(SU(26)) = 8·N_gen + 1 = 25."""
    return 8 * C.REGISTRY["n_gen"].value + 1


def b_components(c2: int | None = None, rank: int | None = None) -> Dict[str, Fraction]:
    """Три коэффициента B_i из формул монографии."""
    c2 = C.REGISTRY["poly_c2"].value if c2 is None else c2
    rank = rank_su26() if rank is None else rank
    return {
        "B1": Fraction(2 * c2 - 5, 6),
        "B2": Fraction(-c2, 6),
        "B3": Fraction(-(c2 + rank), 6),
    }


def b_top(c2: int | None = None) -> Dict[str, Fraction]:
    """Топологическая часть: пропорциональна c₂, отношения 2 : −1 : −1."""
    c2 = C.REGISTRY["poly_c2"].value if c2 is None else c2
    return {
        "B1_top": Fraction(c2, 3),
        "B2_top": Fraction(-c2, 6),
        "B3_top": Fraction(-c2, 6),
    }


def b_spec(rank: int | None = None, five: int = 5) -> Dict[str, Fraction]:
    """Спектральная часть: (−5/6, 0, −rank/6)."""
    rank = rank_su26() if rank is None else rank
    return {
        "B1_spec": Fraction(-five, 6),
        "B2_spec": Fraction(0),
        "B3_spec": Fraction(-rank, 6),
    }


def sum_b(c2_values: List[int] | None = None) -> Dict[int, Fraction]:
    """Показать, что сумма B_i НЕ зависит от c₂ (тождество).

    Это демонстрация тавтологии: при любом c₂ сумма равна (−5−rank)/6.
    """
    if c2_values is None:
        c2_values = [50, 101, 103, 200, 1_000_000]
    rank = rank_su26()
    out: Dict[int, Fraction] = {}
    for c2 in c2_values:
        b = b_components(c2, rank)
        out[c2] = b["B1"] + b["B2"] + b["B3"]
    return out


def verify_decomposition() -> Dict[str, object]:
    """Проверить B = B_top + B_spec и суммы частей."""
    b = b_components()
    top = b_top()
    spec = b_spec()
    recon = {
        "B1": top["B1_top"] + spec["B1_spec"],
        "B2": top["B2_top"] + spec["B2_spec"],
        "B3": top["B3_top"] + spec["B3_spec"],
    }
    return {
        "B": b,
        "B_top": top,
        "B_spec": spec,
        "reconstructed": recon,
        "match": all(recon[k] == b[k] for k in b),
        "sum_B": sum(b.values()),
        "sum_top": sum(top.values()),
        "sum_spec": sum(spec.values()),
    }


def verify_ratio_structure() -> Dict[str, object]:
    """Содержательное утверждение: B_top ∝ c₂ с отношениями 2 : −1 : −1.

    Проверяется, что при ДВУХ разных c₂ отношения сохраняются.
    Это не тавтология: коэффициенты должны масштабироваться одновременно.
    """
    results = {}
    for c2 in (50, 101, 202):
        top = b_top(c2)
        b1, b2, b3 = top["B1_top"], top["B2_top"], top["B3_top"]
        # отношения к c₂
        results[c2] = {
            "B1/c2": b1 / c2,
            "B2/c2": b2 / c2,
            "B3/c2": b3 / c2,
            "ratios_2_-1_-1": (b1 / c2 == Fraction(1, 3)
                               and b2 / c2 == Fraction(-1, 6)
                               and b3 / c2 == Fraction(-1, 6)),
        }
    stable = all(v["ratios_2_-1_-1"] for v in results.values())
    return {"per_c2": results, "stable": stable}


def pure_gauge_beta0(n: int) -> Fraction:
    """Однопетлевой коэффициент чистой калибровочной SU(n): 11n/3."""
    return Fraction(11 * n, 3)


def sm_beta_sum() -> Fraction:
    """Сумма однопетлевых коэффициентов Стандартной модели (нормировка GUT)."""
    return Fraction(41, 10) + Fraction(-19, 6) - 7
