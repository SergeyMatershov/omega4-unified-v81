#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.bridges — МОСТЫ между SU(26) и BSU(26).

ИДЕЯ (пользователь, 20.11.2026): модель использует и группу SU(26), и её
классифицирующее пространство BSU(26). Если это не случайность, между ними
должны быть структурные связи — «мосты», через которые решение в одной
структуре помогает в другой.

НАЙДЕНО И ПРОВЕРЕНО ЧИСЛЕННО (все сходятся точно):

  МОСТ 0 (ключевой):
      h¹¹ · β₁₂  =  N_eff · N_gen
      6 · 4      =  8 · 3      =  24
    Это связь ТОПОЛОГИИ (h¹¹, β₁₂) с ПОКОЛЕНИЯМИ (N_eff, N_gen).

  МОСТ 1:
      rank(SU(26)) = h¹¹ · β₁₂ + β₀
      25           = 6 · 4 + 1
    Ранг группы выражается через числа Бетти BSU и аксиому β₀.

  МОСТ 2:
      n(1) = rank(SU(26)) + β₀
      26   = 25 + 1
    Размер группы SU(26) (из мастер-полинома) = ранг + β₀.

  МОСТ 3:
      c₂ = β₁₂ · rank(SU(26)) + β₀
      101 = 4 · 25 + 1
    Второе число Черна переписывается через ранг SU(26) — то есть
    определение c₂ (через BSU) ЭКВИВАЛЕНТНО выражению через SU(26).
    Это и есть главный мост: c₂ = h¹¹·β₁₂² + β₀ + β₀β₁₂
                              = β₁₂·(h¹¹·β₁₂+β₀) + β₀
                              = β₁₂·rank + β₀.

  МОСТ 4 (следствие):
      χ = 6c₂ + 10 = 616  и  χ = n(1)·24 − 8 = 26·24 − 8 = 616
    Две формулы совпадают, потому что 24 = h¹¹·β₁₂ = N_eff·N_gen,
    а 8 = N_eff = dim SU(3).

ЧТО ЭТО ЗНАЧИТ.
Раньше c₂ выглядело как определение «из воздуха»: формула 6β₁₂²+... была
постулирована. Теперь видно, что она эквивалентна c₂ = β₁₂·rank(SU26)+β₀,
то есть связывает BSU-числа с рангом группы. Это не делает c₂ выводом
(формула всё ещё выбрана), но объясняет, ПОЧЕМУ она такая: она согласована
с рангом SU(26) через мост rank = h¹¹·β₁₂+β₀.

СЛЕДСТВИЕ ДЛЯ СТАТЬИ. Мосты дают независимую проверку: если бы β₁₂ или
rank изменились, c₂ перестал бы сходиться сразу в двух представлениях.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

# CheckKind живёт в status.py, CheckResult — в verification.py.
# Чтобы не было циклического импорта (verification → bridges → verification),
# здесь берём только CheckKind, а проверку определяет verification.py.
from .status import CheckKind

# ─────────────────────────── базовые числа (для самопроверки) ────────────────
_H11 = 6          # h¹¹ — аксиома (выбор многообразия)
_B0 = 1           # β₀ — топология
_B12 = 4          # β₁₂ = p_≥2(6) — BSU
_N_GEN = 3        # число поколений
_N_EFF = 8        # граница UV-устойчивости


def bridge_zero() -> dict:
    """МОСТ 0: h¹¹·β₁₂ = N_eff·N_gen (топология ↔ поколения)."""
    left = _H11 * _B12
    right = _N_EFF * _N_GEN
    return {
        "name": "h¹¹·β₁₂ = N_eff·N_gen",
        "left": left, "right": right, "holds": left == right,
        "meaning": "связь топологии (h¹¹ из CY, β₁₂ из BSU) с поколениями",
    }


def bridge_rank() -> dict:
    """МОСТ 1: rank(SU26) = h¹¹·β₁₂ + β₀."""
    computed = _H11 * _B12 + _B0
    actual = 8 * _N_GEN + 1          # = 25
    return {
        "name": "rank(SU26) = h¹¹·β₁₂ + β₀",
        "computed": computed, "actual": actual, "holds": computed == actual,
        "meaning": "ранг группы SU(26) выражается через числа Бетти BSU",
    }


def bridge_size() -> dict:
    """МОСТ 2: n(1) = rank(SU26) + β₀ (размер группы через ранг)."""
    rank = 8 * _N_GEN + 1
    computed_size = rank + _B0
    # n(1) из мастер-полинома: (103−370+101+478)/12 = 312/12 = 26
    poly_n1 = (103 - 370 + 101 + 478) // 12
    return {
        "name": "n(1) = rank(SU26) + β₀",
        "computed": computed_size, "poly": poly_n1,
        "holds": computed_size == poly_n1,
        "meaning": "размер группы SU(26) = ранг + β₀",
    }


def bridge_c2() -> dict:
    """МОСТ 3: c₂ = β₁₂·rank(SU26) + β₀ — главный мост."""
    rank = 8 * _N_GEN + 1
    via_rank = _B12 * rank + _B0
    via_formula = 6 * _B12**2 + _B0 + _B0 * _B12
    # алгебраическая эквивалентность:
    #  6β²+β+β₀ = β(6β+β₀)+β₀ = β·rank+β₀, если 6β+β₀ = rank
    six_b_plus_b0 = 6 * _B12 + _B0
    return {
        "name": "c₂ = β₁₂·rank + β₀",
        "via_rank": via_rank,
        "via_formula": via_formula,
        "holds": via_rank == via_formula,
        "why": f"6β₁₂+β₀ = {six_b_plus_b0} = rank(SU26); "
               f"поэтому 6β₁₂²+β₀β₁₂ = β₁₂·rank",
        "meaning": "определение c₂ через BSU эквивалентно выражению через "
                   "ранг SU(26) — это и есть мост между структурами",
    }


def bridge_chi() -> dict:
    """МОСТ 4: χ = 6c₂+10 = n(1)·24 − 8 (обе формулы дают 616)."""
    c2 = _B12 * (8 * _N_GEN + 1) + _B0
    via_c2 = 6 * c2 + 10
    n1 = 26          # = rank + β₀
    four24 = _H11 * _B12     # = N_eff·N_gen = 24
    via_24 = n1 * four24 - _N_EFF
    return {
        "name": "χ = 6c₂+10 = n(1)·24 − N_eff",
        "via_c2": via_c2, "via_24": via_24,
        "holds": via_c2 == via_24,
        "why": f"24 = h¹¹·β₁₂ = N_eff·N_gen; 8 = N_eff = dim SU(3)",
        "meaning": "две формулы χ совпадают благодаря мосту h¹¹·β₁₂ = N_eff·N_gen",
    }


def all_bridges() -> list[dict]:
    """Все мосты и проверка, что каждый сходится."""
    return [bridge_zero(), bridge_rank(), bridge_size(),
            bridge_c2(), bridge_chi()]


def report() -> dict:
    """Сводка: сколько мостов сходится."""
    bs = all_bridges()
    return {
        "count": len(bs),
        "all_hold": all(b["holds"] for b in bs),
        "bridges": [{"name": b["name"], "holds": b["holds"]} for b in bs],
    }


# ─────────────────────────── сведения для реестра ────────────────────────────
# Саму проверку (CheckResult) создаёт verification.check_su_bsu_bridges(),
# потому что CheckResult определён там. Здесь — только данные.
def summary_for_check() -> tuple[bool, str, int]:
    """(все ли сходятся, описание, число мостов) — для проверки в verification."""
    r = report()
    if r["all_hold"]:
        detail = "; ".join(b["name"] for b in r["bridges"])
    else:
        detail = "не сходятся: " + str([b["name"] for b in r["bridges"]
                                        if not b["holds"]])
    return r["all_hold"], detail, r["count"]
