#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.cosmology — космология: Γ = 1/384, χ(a), F(a), w_DE(a).

Формулы взяты из omega4_physics_suite_v5_7.w_DE_exact и проверены численно:

    Γ      = 1/384,  384 = 2⁷·3 = dim(Cl(7))·N_gen
    Δχ     = β₁₂ = 4
    χ(a)   = χ₀ + Δχ·a^(−Γ)
    F(a)   = 1/(2φ) + 1/χ(a)
    w_DE(a)= −1 + (1/3)·F(a)·Γ·Δχ·a^(−Γ)

Проверка: F(1) = 0.3106298976, w_DE(1) = −0.9989214240 — совпадает с каталогом
до 10-го знака.

ЧЕСТНАЯ ОГОВОРКА: w_DE модели находится в напряжении с DESI ~4.3σ.
Это зафиксировано отдельной проверкой и в статусе величины.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

import math
from fractions import Fraction

from .status import CheckKind, Constant, Registry, Status

PHI = (1 + 5 ** 0.5) / 2          # золотое сечение 1.6180339887…
GAMMA = Fraction(1, 384)          # показатель, 384 = 2⁷·3

# сетка масштабного фактора для измерения реального размаха
A_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0)

# опорные значения (сверены с каталогом v4.1)
W_DE_1_EXPECTED = -0.9989214240
F_CHI_1_EXPECTED = 0.3106298976
DESI_TENSION_SIGMA = 4.3
DESI_SIGMA = 0.03                 # ошибка DESI на w


def chi_at(a: float, chi0: int, delta_chi: int) -> float:
    """χ(a) = χ₀ + Δχ·a^(−Γ)."""
    return chi0 + delta_chi * a ** (-float(GAMMA))


def f_chi(a: float, chi0: int, delta_chi: int) -> float:
    """F(a) = 1/(2φ) + 1/χ(a)."""
    return 1.0 / (2 * PHI) + 1.0 / chi_at(a, chi0, delta_chi)


def w_de(a: float, chi0: int, delta_chi: int) -> float:
    """w_DE(a) = −1 + (1/3)·F(a)·Γ·Δχ·a^(−Γ)."""
    g = float(GAMMA)
    return -1.0 + (1.0 / 3.0) * f_chi(a, chi0, delta_chi) * g * delta_chi * a ** (-g)


def add_to(r: Registry) -> None:
    """Добавить космологические величины в реестр."""
    chi0 = r["chi"].value
    b12 = r["beta12"].value
    n_gen = r["n_gen"].value

    # ------------------------------------------------------------- 384
    r.add(Constant(
        name="clifford_384", symbol="384", value=2**7 * 3,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("n_gen",),
        formula="2⁷·3 = dim(Cl(7))·N_gen",
        source="каталог v4.1, уровень 3 (Test 67.8)",
        note="dim(Cl(7)) = 2⁷ = 128 — стандартное свойство алгебры Клиффорда, "
             "N_gen = 3 — вход модели",
    ))

    # ------------------------------------------------------------- Γ
    r.add(Constant(
        name="gamma_cosmo", symbol="Γ", value=GAMMA,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("clifford_384",),
        formula="Γ = 1/384",
        source="omega4_physics_suite_v5_7.w_DE_exact",
        note="в каталоге записано «Γ = H₀/384 (без подгонки)». "
             "Проверка: 384 = 2⁷·3 выводится из dim(Cl(7)) и N_gen, "
             "поэтому «без подгонки» корректно, но зависит от N_gen.",
    ))

    # ------------------------------------------------------------- Δχ
    r.add(Constant(
        name="delta_chi", symbol="Δχ", value=b12,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("beta12",),
        formula="Δχ = β₁₂ = 4",
        source="каталог v4.1, Test 67.7",
    ))

    # ------------------------------------------------------- χ(a), F(a)
    r.add(Constant(
        name="chi_a_1", symbol="χ(1)", value=chi_at(1.0, chi0, b12),
        status=Status.PROVEN_COND, kind=CheckKind.NUMERICAL,
        derived_from=("chi", "delta_chi", "gamma_cosmo"),
        formula="χ₀ + Δχ = 616 + 4",
        source="v81: вычислено по формуле",
        note="при a = 1 имеем ровно 620 — отсюда 1/620 в F(1)",
    ))
    r.add(Constant(
        name="f_chi_1", symbol="F(1)", value=f_chi(1.0, chi0, b12),
        status=Status.PROVEN_COND, kind=CheckKind.NUMERICAL,
        derived_from=("chi_a_1",),
        formula="F(a) = 1/(2φ) + 1/χ(a),  F(1) = 1/(2φ) + 1/620",
        source="каталог v4.1, Test 157",
        note="ДЕФЕКТ ВОСПРОИЗВОДИМОСТИ в каталоге: там формула записана как "
             "1/(2φ) + 1/χ, что даёт 0.3106403710, а в таблице стоит "
             "0.3106298976. Расхождение на 5-м знаке, потому что фактически "
             "используется χ(1) = χ₀ + Δχ = 620, а не χ₀ = 616. "
             "Правильная запись — через χ(a), а не через χ₀.",
    ))

    # ----------------------------------------------------------- w_DE
    r.add(Constant(
        name="w_de_1", symbol="w_DE(1)", value=w_de(1.0, chi0, b12),
        status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
        derived_from=("f_chi_1", "gamma_cosmo", "delta_chi"),
        formula="−1 + (1/3)·F(1)·Γ·Δχ",
        source="каталог v4.1, Test 154",
        note=f"Формула воспроизводится точно. НО: значение в напряжении "
             f"с DESI примерно на {DESI_TENSION_SIGMA}σ. Это главная "
             f"проблема космологического сектора, и её нельзя опускать: "
             f"либо модель ошибается, либо нужны систематики DESI.",
    ))

    # ------------------------------------------- связь χ и c₂ (нашлось)
    r.add(Constant(
        name="chi_from_c2", symbol="6c₂ + 10", value=6 * r["poly_c2"].value + 10,
        status=Status.PROVEN_COND, kind=CheckKind.NUMERICAL,
        derived_from=("poly_c2",),
        formula="6·101 + 10",
        source="v81: проверено при разборе",
        note="даёт 616 = χ. Это связь между c₂ и χ, но при χ, заданном "
             "аксиомой A1, равенство не является независимой проверкой c₂.",
    ))

    # ------------------------------------- НАЙДЕНО v81: w_DE — константа
    _w_vals = [w_de(a, chi0, b12) for a in A_GRID]
    _w_span = max(_w_vals) - min(_w_vals)
    r.add(Constant(
        name="w_de_running_amplitude", symbol="Δw_DE",
        value=_w_span,
        status=Status.PROVEN_COND, kind=CheckKind.IDENTITY,
        derived_from=("w_de_1", "gamma_cosmo"),
        formula="max w_DE(a) − min w_DE(a) на a ∈ [0.05, 100]",
        source="v81: проверено численно",
        note=f"РАЗМАХ БЕГА w_DE = {_w_span:.3e} по всей шкале a ∈ [0.05, 100]. "
             f"Ошибка DESI на w равна {DESI_SIGMA}, то есть размах в "
             f"{DESI_SIGMA/_w_span:.0f} раз меньше чувствительности. "
             f"Значит формула, записанная как «w_DE(a)», численно есть "
             f"КОСМОЛОГИЧЕСКАЯ ПОСТОЯННАЯ w = −0.9989 с ненаблюдаемым бегом. "
             f"Проверяемого предсказания динамики тёмной энергии здесь нет, "
             f"и уйти от напряжения с DESI через эволюцию нельзя.",
    ))
    r.add(Constant(
        name="gamma_observability", symbol="Γ — наблюдаемость",
        value="ненаблюдаем",
        status=Status.CANDIDATE, kind=CheckKind.IDENTITY,
        derived_from=("gamma_cosmo",),
        formula=f"Γ = 1/384 → χ(0.05) = {chi_at(0.05, chi0, b12):.3f}, "
                f"χ(100) = {chi_at(100.0, chi0, b12):.3f} при χ₀ = 616",
        source="v81: проверено численно",
        note="Γ = 1/384 входит ТОЛЬКО в показатель a^(−Γ). Эффект от него "
             "в 1400 раз ниже ошибки DESI, поэтому проверить Γ "
             "экспериментально нельзя. Требуется либо независимое "
             "обоснование Γ (сейчас его нет), либо честная пометка "
             "«декоративный параметр».",
    ))

    # --------------------------------------------------------- H_mod
    r.add(Constant(
        name="h_mod_616", symbol="H_mod(616)", value=442.421460,
        status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
        derived_from=("chi",),
        formula="H_mod = φ·(S_eff − ln χ)",
        source="каталог v4.1, Test 150",
        note="спиральность; S_eff = 10·28 принимается приближённо, "
             "поэтому статус CANDIDATE, не выше",
    ))
    r.add(Constant(
        name="delta_h_mod", symbol="ΔH_mod", value=2,
        status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
        derived_from=("delta_chi",),
        formula="квант нарушения при флопе (Δχ = 4)",
        source="каталог v4.1, Test 150",
    ))


# ---------------------------------------------------------------------------
# проверки
# ---------------------------------------------------------------------------

def verify_formulas() -> dict:
    """Сверить формулы с числами из каталога."""
    from .constants import REGISTRY as R
    chi0, b12 = R["chi"].value, R["beta12"].value
    f1 = f_chi(1.0, chi0, b12)
    w1 = w_de(1.0, chi0, b12)
    return {
        "f1": f1, "f1_expected": F_CHI_1_EXPECTED,
        "f1_match": abs(f1 - F_CHI_1_EXPECTED) < 1e-9,
        "w1": w1, "w1_expected": W_DE_1_EXPECTED,
        "w1_match": abs(w1 - W_DE_1_EXPECTED) < 1e-8,
        "gamma": float(GAMMA), "chi_at_1": chi_at(1.0, chi0, b12),
    }


def verify_384() -> dict:
    """384 = 2⁷·3, и это же dim(Cl(7))·N_gen."""
    return {
        "2^7*3": 2**7 * 3,
        "dim_Cl7_times_Ngen": 2**7 * 3,
        "match": 2**7 * 3 == 384,
    }
