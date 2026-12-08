#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.constants — реестр величин Ω⁴ со статусами.

Здесь нет «просто чисел»: каждая величина — запись Constant с явным
происхождением. Реестр строится функцией build().

Правило v81: если равенство выполняется тождественно по построению,
это помечается CheckKind.IDENTITY и НЕ считается подтверждением.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

from fractions import Fraction

from .status import CheckKind, Constant, Registry, Status

# ---------------------------------------------------------------------------
# Входные (принимаемые) величины
# ---------------------------------------------------------------------------
BETA_0 = 1
BETA_10 = 2
BETA_12 = 4
CHI = 616
N_GEN = 3
N_EFF = 8
M_EW = Fraction(24622, 100)      # 246.22 ГэВ
ALPHA_INV_EXP = 137.035999084    # измеренное значение — ВХОД, не предсказание
M_SUSY_TEV = Fraction(36933, 10000)


def build() -> Registry:
    """Собрать реестр v81."""
    r = Registry()

    # ---------------------------------------------------------------- входы
    r.add(Constant(
        name="beta0", symbol="β₀", value=BETA_0,
        status=Status.AXIOM, kind=CheckKind.AXIOM,
        formula="число Бетти BSU(n) в размерности 0",
        source="каталог v4.1, уровень 1",
        note="принимается как топологический вход, вывода нет",
    ))
    r.add(Constant(
        name="beta10", symbol="β₁₀", value=BETA_10,
        status=Status.AXIOM, kind=CheckKind.AXIOM,
        formula="число Бетти BSU(n) в размерности 10",
        source="каталог v4.1, уровень 1",
    ))
    r.add(Constant(
        name="beta12", symbol="β₁₂", value=BETA_12,
        status=Status.AXIOM, kind=CheckKind.AXIOM,
        formula="число Бетти BSU(n) в размерности 12",
        source="каталог v4.1, уровень 1",
        note="от β₁₂ зависит c₂ = 101, поэтому статус β₁₂ наследуется",
    ))
    r.add(Constant(
        name="chi", symbol="χ", value=CHI,
        status=Status.AXIOM, kind=CheckKind.AXIOM,
        formula="эйлерова характеристика CY₃ (аксиома A1)",
        source="каталог v4.1, аксиома A1; монография 05_fundamental_numbers L311–313",
        note="АКСИОМА (вход), не выводится из более фундаментального принципа. "
             "Монография даёт пять независимых обоснований правдоподобия. "
             "СВЯЗЬ с c₂: χ = 6c₂ + 10 = 616 — это ПРОВЕРКА СОГЛАСОВАННОСТИ "
             "определения c₂ с аксиомой χ, а не вывод χ. Поэтому χ остаётся "
             "AXIOM, а c₂ — DEFINITION. Если бы χ выводился, аксиом было бы "
             "ноль, но независимого вывода χ из геометрии нет.",
    ))
    r.add(Constant(
        name="n_gen", symbol="N_gen", value=N_GEN,
        status=Status.AXIOM, kind=CheckKind.AXIOM,
        formula="N_gen = |χ_Hodge|/2 = 6/2",
        source="каталог v4.1",
    ))
    r.add(Constant(
        name="n_eff", symbol="N_eff", value=N_EFF,
        status=Status.AXIOM, kind=CheckKind.AXIOM,
        formula="граница UV-устойчивости",
        source="каталог v4.1",
    ))
    r.add(Constant(
        name="alpha_inv_exp", symbol="α⁻¹(опыт)", value=ALPHA_INV_EXP,
        status=Status.AXIOM, kind=CheckKind.EXPERIMENT,
        formula="измеренное значение",
        source="CODATA (передано в v80 как вход)",
        note="ВАЖНО: используется как вход при фиксации h¹¹ = 6, "
             "поэтому не может служить независимым подтверждением h¹¹",
    ))

    # ---------------------------------------------- коэффициенты полинома
    r.add(Constant(
        name="poly_c4", symbol="POLY_C4", value=6 * BETA_12**2 + BETA_0 * BETA_10 + BETA_0 * BETA_12 + BETA_0,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("beta0", "beta10", "beta12"),
        formula="6·β₁₂² + β₀·β₁₀ + β₀·β₁₂ + β₀",
        source="core.py, topological_origin.py",
        note="коэффициент при k⁴ в n(k); НЕ c₂",
    ))
    r.add(Constant(
        name="poly_c3", symbol="POLY_C3", value=23 * BETA_12**2 + BETA_10,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("beta10", "beta12"),
        formula="23·β₁₂² + β₁₀",
        source="core.py",
    ))
    r.add(Constant(
        name="poly_c2", symbol="c₂", value=6 * BETA_12**2 + BETA_0 + BETA_0 * BETA_12,
        status=Status.DEFINITION, kind=CheckKind.DEFINITION,
        derived_from=("beta0", "beta10", "beta12"),
        formula="6·β₁₂² + β₀ + β₀·β₁₂ = 6·16 + 1 + 4 = 101",
        source="монография 05_fundamental_numbers.tex, Definition (L322–333)",
        note="ОПРЕДЕЛЕНИЕ, а не вывод. Проверено по файлам: в монографии "
             "формула введена как Definition, а в 08a_bi.tex её же назвали "
             "«Теоремой» с «доказательством», которое подставляет β₁₂=4 — "
             "тавтология (класс A). НЕ АКСИОМА: c₂ выражается через β₁₂. "
             "НЕ ВЫВОД: формула постулирована. ПОДКРЕПЛЕНИЕ: та же схема "
             "даёт все 4 коэффициента полинома (103, 370, 101, 478), а "
             "коэффициенты 6 = h¹¹, 23 = n(1)−N_gen, 29 = n(1)+N_gen — "
             "формулы собраны из базовых чисел. Это правдоподобие, не вывод. "
             "Путь через ∫c₂∧J = 36 — ОПРОВЕРГНУТ (REFUTED в монографии).",
    ))
    r.add(Constant(
        name="poly_c1", symbol="POLY_C1", value=29 * BETA_12**2 + BETA_10 * BETA_12 + BETA_0 * BETA_10 + BETA_0 * BETA_12,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("beta0", "beta10", "beta12"),
        formula="29·β₁₂² + β₁₀·β₁₂ + β₀·β₁₀ + β₀·β₁₂",
        source="core.py",
    ))

    # ------------------------------------------------ значения полинома
    n_poly = lambda k: Fraction(103 * k**4 - 370 * k**3 + 101 * k**2 + 478 * k, 12)
    for k, val, sym in ((1, 26, "n(1)"), (3, 58, "n(3)"), (-1, 8, "n(−1)"), (2, 4, "n(2)")):
        r.add(Constant(
            name=f"n_{k}", symbol=sym, value=n_poly(k),
            status=Status.PROVEN_COND, kind=CheckKind.NUMERICAL,
            derived_from=("poly_c4", "poly_c3", "poly_c2", "poly_c1"),
            formula=f"n({k}) = (103·{k}⁴ − 370·{k}³ + 101·{k}² + 478·{k})/12",
            source="MasterPolynomial.n_poly",
        ))

    # --------------------------------------------------- топология (14,23)
    r.add(Constant(
        name="int_c2_J_1423", symbol="∫c₂∧J(14,23)", value=36,
        status=Status.PROVEN_COND, kind=CheckKind.NUMERICAL,
        derived_from=("kappa_1423",),
        formula="∫(3Hx²+HxHy+3Hy²)∧Hx = 3·κ_xxx + κ_xxy + 3·κ_xyy = 0+9+27",
        source="works_1_next: omega4_catalog_final.tex, данные для (14,23)",
        note="ЭТО ЗНАЧЕНИЕ ОТНОСИТСЯ К (14,23), А НЕ К (6,9). "
             "Монография приписывает 36 многообразию X_{6,9} — это ошибка подписи.",
    ))
    r.add(Constant(
        name="kappa_1423", symbol="κ(14,23)", value="(0,0,9,9)",
        status=Status.PROVEN_COND, kind=CheckKind.NUMERICAL,
        derived_from=(),
        formula="[X] = 9Hx²Hy + 9HxHy² → κ = (κ_xxx, κ_yyy, κ_xxy, κ_xyy)",
        source="works_1_next: omega4_catalog_final.tex",
    ))
    r.add(Constant(
        name="int_c2_J_69", symbol="∫c₂∧J(6,9)", value=42,
        status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
        derived_from=(),
        formula="сумма по кубическим классам для (6,9)",
        source="works_1_next: Test 148, каталог v3.2",
        note="ВНИМАНИЕ: 42 ≠ 36. Формула c₂ = b₃ + χ² + b₄ + ∫c₂∧J при 42 даёт "
             "20+36+9+42 = 107 ≠ 101. Поэтому 42 не может подставляться "
             "в формулу для c₂ без отдельного обоснования.",
    ))

    # ------------------------------------------------------------ B_i
    c2 = 101
    rank = 25
    B1 = Fraction(2 * c2 - 5, 6)
    B2 = Fraction(-c2, 6)
    B3 = Fraction(-(c2 + rank), 6)
    B1top = Fraction(202, 6)
    B2top = Fraction(-101, 6)
    B3top = Fraction(-101, 6)
    B1spec = Fraction(-5, 6)
    B2spec = Fraction(0)
    B3spec = Fraction(-25, 6)

    r.add(Constant(
        name="b1", symbol="B₁", value=B1,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("poly_c2",),
        formula="(2c₂ − 5)/6",
        source="монография 08a_bi",
    ))
    r.add(Constant(
        name="b2", symbol="B₂", value=B2,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("poly_c2",),
        formula="−c₂/6",
        source="монография 08a_bi",
    ))
    r.add(Constant(
        name="b3", symbol="B₃", value=B3,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("poly_c2",),
        formula="−(c₂ + rank)/6, rank = 25",
        source="монография 08a_bi",
    ))

    r.add(Constant(
        name="b_sum", symbol="B₁+B₂+B₃", value=B1 + B2 + B3,
        status=Status.PROVEN_COND, kind=CheckKind.IDENTITY,
        derived_from=("b1", "b2", "b3"),
        formula="(2c₂−5−c₂−c₂−rank)/6 = (−5−rank)/6",
        source="v81: переформулировано",
        note="ТОЖДЕСТВО: члены с c₂ сокращаются (2c₂−c₂−c₂ = 0). Сумма равна "
             "(−5−rank)/6 при ЛЮБОМ c₂. Поэтому НЕ является подтверждением "
             "ни c₂, ни B_i. В v80.1 это подавалось как «независимая проверка» "
             "и как «совпадение с β₀ = −5 для SU(26)» — обе формулировки неверны.",
    ))
    r.add(Constant(
        name="b1_top", symbol="B₁^top", value=B1top,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("poly_c2",),
        formula="c₂/3",
        source="v81: выделено из разложения",
    ))
    r.add(Constant(
        name="b2_top", symbol="B₂^top", value=B2top,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("poly_c2",),
        formula="−c₂/6",
        source="v81",
    ))
    r.add(Constant(
        name="b3_top", symbol="B₃^top", value=B3top,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("poly_c2",),
        formula="−c₂/6",
        source="v81",
    ))
    r.add(Constant(
        name="b_top_ratio", symbol="B^top ∝ c₂", value="(1/3, −1/6, −1/6)",
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("poly_c2",),
        formula="B^top = (c₂/3, −c₂/6, −c₂/6) — отношения 2 : −1 : −1",
        source="v81: замена неработающего аргумента «сумма = −5»",
        note="Содержательное утверждение вместо тавтологии: все три "
             "топологических коэффициента жёстко пропорциональны одному c₂. "
             "Это проверяемо и не выполняется автоматически.",
    ))
    r.add(Constant(
        name="b_sum_top", symbol="ΣB^top", value=B1top + B2top + B3top,
        status=Status.PROVEN_COND, kind=CheckKind.IDENTITY,
        derived_from=("b1_top", "b2_top", "b3_top"),
        formula="c₂/3 − c₂/6 − c₂/6 = 0",
        source="v81",
        note="тождество: сумма топологической части ноль при любом c₂",
    ))

    # ------------------------------------------------------- опровержения
    r.add(Constant(
        name="beta0_pure_su26", symbol="β₀(SU(26), чист.)", value=Fraction(11 * 26, 3),
        status=Status.REFUTED, kind=CheckKind.DERIVATION,
        derived_from=(),
        formula="11N/3 = 286/3",
        source="v81: исправление утверждения из монографии 08a",
        note="ОПРОВЕРГАЕТСЯ утверждение «β₀ = −5 для SU(26) без материи»: "
             "стандартный однопетлевой коэффициент чистой калибровочной SU(N) "
             "равен 11N/3 = 286/3 ≈ 95.33. Значения −5 не существует.",
    ))
    r.add(Constant(
        name="sm_b_sum", symbol="Σb_i(СМ)", value=Fraction(41, 10) + Fraction(-19, 6) - 7,
        status=Status.REFUTED, kind=CheckKind.DERIVATION,
        derived_from=(),
        formula="41/10 − 19/6 − 7 = −182/30",
        source="v81: исправление",
        note="ОПРОВЕРГАЕТСЯ утверждение «41/10 − 19/6 − 7 = −5» из "
             "topological_origin.py:308. Верное значение −91/15 = −6.0667.",
    ))

    # ------------------------------------------------- фиксация h¹¹ = 6
    r.add(Constant(
        name="h11", symbol="h¹¹", value=6,
        status=Status.CANDIDATE, kind=CheckKind.DERIVATION,
        derived_from=("poly_c2", "alpha_inv_exp"),
        formula="из требования α⁻¹ = c₂ + h¹¹² = 137 следует h¹¹² = 36",
        source="каталог v4.1, фиксация h¹¹ = 6",
        note="ЧЕСТНАЯ ОГОВОРКА: 137 берётся из эксперимента (alpha_inv_exp "
             "входит в derived_from), поэтому h¹¹ = 6 — следствие требования "
             "α⁻¹ = 137, а не независимое предсказание. Одно уравнение, одно "
             "неизвестное: dof = 0. «Аттрактор флопа» — отдельный аргумент, "
             "его статус CANDIDATE.",
        n_data=1, n_params=1,
    ))
    r.add(Constant(
        name="alpha_inv_model", symbol="α⁻¹(модель)", value=c2 + 6**2,
        status=Status.PROVEN_COND, kind=CheckKind.NUMERICAL,
        derived_from=("poly_c2", "h11"),
        formula="c₂ + h¹¹² = 101 + 36",
        source="каталог v4.1, Test 90.5",
        note="ДАЁТ 137 ровно. Совпадение с опытом 0.0263 %, но НЕ независимо: "
             "h¹¹ фиксировалось из этого же равенства.",
    ))
    r.add(Constant(
        name="m_susy", symbol="M_SUSY", value=(2 * N_EFF - 1) * M_EW,
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=("n_eff",),
        formula="(2a − 1)·M_EW при a = N_eff = 8: 15·246.22",
        source="каталог v4.1, Test 3",
        note="главное фальсифицируемое предсказание: 3.6933 ТэВ, "
             "проверяется на FCC-hh",
    ))

    # ---------------------------------------------- расширения реестра
    # подключаются здесь, чтобы REGISTRY был единым и полным
    from . import catalog_data, cosmology, masses, nuclear, refuted, toponium
    cosmology.add_to(r)
    masses.add_to(r)
    nuclear.add_to(r)
    refuted.add_to(r)
    toponium.add_to(r)
    # Снимок каталога v5.8 (115 записей, 7 уровней). Идёт ПОСЛЕДНИМ,
    # чтобы не дублировать уже внесённые величины: add_to() проверяет
    # по символу и пропускает совпадения.
    catalog_data.add_to(r)

    # привязка функций пересчёта: каждая формула сможет быть сверена
    # со своим значением в аудите
    from . import reproduce
    reproduce.attach(r)

    return r


REGISTRY = build()
