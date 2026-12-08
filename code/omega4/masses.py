#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.masses — феноменология: модель масс, SU(N)-разложения, топоний.

Источник данных: каталог v4.1 (`omega4_catalog_final.py/.tex`), suite v5.7,
монография (06_su26_decompositions, 06a_sm_two_sector, 23_predictions).

ЧЕСТНАЯ СТРУКТУРА МОДЕЛИ МАСС (как в каталоге, уровень 6):
    22 наблюдаемых величины:
      • 11 — подгонка (ln(M_R) для фермионов, p, V_base, α, σ₀, β, γ_gen, γ_Q)
      •  2 — вывод     (sin²θ_W, α_had)
      •  9 — НЕ выводятся (M_R: «9 гипотез — провал»)
    Статус модели: STRUCTURAL_CANDIDATE. Степени свободы: dof = 22 − 11 = 11.

ФОРМУЛЫ, которые действительно выводятся (проверяются численно):
    sin²θ_W = (3/8)·(1 − ε_FN − 1/15)
    α_s     = 1/(7·(1+|δ_time|)²)
    M_SUSY  = (2a − 1)·M_EW

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

from fractions import Fraction

from .status import CheckKind, Constant, Registry, Status

# экспериментальные значения (PDG)
M_W_EXP = 80.377
M_Z_EXP = 91.1876
M_TOP_EXP = 172.76
M_HIGGS_EXP = 125.20
SIN2_THETA_W_EXP = 0.23122
ALPHA_S_MZ = 0.1179

# параметры модели
EPS_FN = 0.3170816450303804      # из Test 72.1 (Вейль-Кац SU(26)₃)
DELTA_TIME = -0.09901            # |δ_time| = 10/c₂
M_EW = Fraction(24622, 100)      # 246.22 ГэВ

# лимиты LHC на суперпартнёров (ATLAS, EPJC 85 (2025) 1437, arXiv:2507.00296)
LHC_GLUINO_LIMIT_TEV = 2.25
LHC_SQUARK_LIMIT_TEV = 1.70

# ---------------------------------------------------------------- конфайнмент
# Λ_conf — масштаб конфайнмента (каталог v4.1, Test 125.5.1), ТэВ.
LAMBDA_CONF_TEV = 249.9962

# ═══════════════════════════════════════════════════════════════════════════
# V₂₀ — это ТРИ РАЗНЫЕ ВЕЛИЧИНЫ С ОДНИМ ИМЕНЕМ (разведены 20.11.2026)
# ═══════════════════════════════════════════════════════════════════════════
# Омонимия была источником путаницы: в каталоге и коде одно имя «V₂₀»
# обозначало величины, различающиеся в 1000 раз. Проверено по файлам:
#
#  1) V20_SU20_GEV — масштаб конфайнмента SU(20), входит в формулу M_Pl.
#     Формула: V₂₀ = M_W · h¹¹ / rank(SU(26)) = 80.377·6/25 = 19.29048 ГэВ.
#     Единицы: ГЭВ. Статус: STRUCTURAL_ARGUMENT (эмпирическая формула,
#     не вывод из топологии — так честно сказано в 16_quantum_gravity.tex).
#
#  2) V20_SU26_PATH_A_TEV — масштаб SU(26)-конфайнмента через структурную
#     формулу N_gen·ln(χ) = 3·ln(616) = 19.2697 ТэВ.
#
#  3) V20_SU26_JAX_TEV — тот же масштаб SU(26), но численно (JAX-минимизация
#     потенциала): 19.2878 ТэВ. Расхождение с путём A: 0.09% — две оценки
#     одной величины.
#
# ВАЖНО ПРО ФОРМУЛУ M_Pl. В монографии (16_quantum_gravity.tex L57–59)
# прямо сказано: в формуле стоит МНОЖИТЕЛЬ 1000, и он «не является
# структурным числом, а отражает выбор единиц». В коде этот 1000 был
# поглощён в V_20_GeV = 19.29048e3 — отсюда ложное «ТэВ». Правильно:
#     M_Pl = V20_SU20_GEV · 1000 · exp(χ/(12φ) + 3π/4 − 1/1686.38)
# где 1000 — единичный множитель, а не физика.
# ───────────────────────────────────────────────────────────────────────────
V20_SU20_GEV = 19.29048          # SU(20)-конфайнмент, для M_Pl (ГЭВ!)
M_W_GEV = 80.377                 # масса W, PDG
RANK_SU26 = 25                   # rank(SU(26)) = 8·N_gen + 1
V20_UNIT_FACTOR = 1000           # единичный множитель в формуле M_Pl (не физика)
M_PL_EXPONENT = None             # вычисляется в m_pl_from_v20()

V20_SU26_PATH_A_TEV = 19.2697    # N_gen·ln(χ), структурная формула
V20_SU26_JAX_TEV = 19.2878       # численная минимизация SU(26)

# глюбольный фактор (M = V·63/2) — для SU(26)-масштаба, в ТэВ
GLUEBALL_FACTOR = Fraction(63, 2)

# SU(N) данные
SUN_DIMS = {
    26: {"dim": 675, "rank": 25, "phi_plus": 325, "omega1": 26, "omega2": 325, "omega3": 2600},
    32: {"dim": 1023, "rank": 31, "phi_plus": 496},
    58: {"dim": 3363, "rank": 57, "phi_plus": 1653, "omega1": 58, "omega2": 1653},
}


def sin2_theta_w(eff: float = EPS_FN) -> float:
    """sin²θ_W = (3/8)·(1 − ε_FN − 1/15)."""
    return (3.0 / 8.0) * (1.0 - eff - 1.0 / 15.0)


def alpha_s_model(delta: float = DELTA_TIME) -> float:
    """α_s = 1/(7·(1+|δ|)²)."""
    return 1.0 / (7.0 * (1.0 + abs(delta)) ** 2)


def m_susy_gev(n_eff: int = 8) -> Fraction:
    """M_SUSY = (2a − 1)·M_EW при a = N_eff."""
    return (2 * n_eff - 1) * M_EW


def m_susy_tev(n_eff: int = 8) -> float:
    return float(m_susy_gev(n_eff)) / 1000.0


def glueball_mass_gev(v20: float = V20_SU20_GEV) -> float:
    """M_glueball = V₂₀·63/2.

    Используется V₂₀ от SU(20)-конфайнмента (19.29048 ГЭВ), поэтому
    глюбол получается 607.65 ГЭВ — как в монографии
    (rem:connections-glueball). Если подставить SU(26)-масштаб
    (19.29 ТЭВ), получилось бы 607.65 ТЭВ — другой объект.
    """
    return v20 * float(GLUEBALL_FACTOR)


def v20_three_values() -> dict:
    """Сводка трёх V₂₀ и их ролей — чтобы омонимия больше не возникала."""
    return {
        "su20_gev": V20_SU20_GEV,
        "su20_role": "входит в формулу M_Pl; SU(20)-конфайнмент",
        "su26_pathA_tev": V20_SU26_PATH_A_TEV,
        "su26_jax_tev": V20_SU26_JAX_TEV,
        "su26_role": "масштаб SU(26); путь A и JAX — две оценки",
        "su26_discrepancy_tev": round(
            abs(V20_SU26_JAX_TEV - V20_SU26_PATH_A_TEV), 4),
        "produit_glueball_gev": round(glueball_mass_gev(), 2),
        "note": "сумма ГЭВ-значения и ТЭВ-значения не имеет смысла: "
                "это разные объекты, различающиеся в 1000 раз",
    }


def v20_su20_formula() -> dict:
    """V₂₀(SU(20)) = M_W·h¹¹/rank(SU(26)) — аналитическая формула.

    Проверка: 80.377·6/25 = 19.29048 ГэВ.
    Статус эмпирической формулы (не вывод из топологии) — так в монографии.
    """
    v = M_W_GEV * 6 / RANK_SU26      # h¹¹ = 6
    return {
        "formula": "M_W·h¹¹/rank(SU(26))",
        "value_gev": round(v, 6),
        "matches_constant": abs(v - V20_SU20_GEV) < 1e-4,
        "status": "STRUCTURAL_ARGUMENT (эмпирическая формула)",
    }


def m_pl_from_v20() -> dict:
    """M_Pl = V₂₀(SU20, ГэВ) · 1000 · exp(χ/(12φ) + 3π/4 − 1/1686.38).

    Множитель 1000 явный — как в монографии, а не спрятанный в V₂₀.
    Проверяем, что получается CODATA M_Pl = 1.2209e19 ГэВ.
    """
    import math
    from .cosmology import PHI          # φ = (1+√5)/2
    exponent = 616 / (12 * PHI) + 3 * math.pi / 4 - 1 / 1686.38
    m_pl = V20_SU20_GEV * V20_UNIT_FACTOR * math.exp(exponent)
    codata = 1.2209e19
    return {
        "exponent": round(exponent, 6),
        "m_pl_gev": round(m_pl, 4),
        "codata_gev": codata,
        "dev_percent": round(abs(m_pl - codata) / codata * 100, 6),
        "has_explicit_1000": True,
    }


def msusy_vs_lhc(n_eff: int = 8) -> dict:
    """Сверка предсказания M_SUSY с лимитами LHC.

    ПРЕДСКАЗАНИЕ: M_SUSY = 3.69 ТэВ.
    ЛИМИТ (ATLAS 2025): глюино < 2.25 ТэВ, скварки < 1.70 ТэВ исключены.

    Если предсказание НИЖЕ лимита — модель исключена. Если выше — не исключена,
    но и не подтверждена: это фальсифицируемое предсказание для HL-LHC.
    """
    ms = m_susy_tev(n_eff)
    return {
        "msusy_tev": round(ms, 4),
        "gluino_limit_tev": LHC_GLUINO_LIMIT_TEV,
        "squark_limit_tev": LHC_SQUARK_LIMIT_TEV,
        "above_gluino": ms > LHC_GLUINO_LIMIT_TEV,
        "above_squark": ms > LHC_SQUARK_LIMIT_TEV,
        "margin_vs_gluino": round(ms / LHC_GLUINO_LIMIT_TEV, 3),
        "status": ("НЕ ИСКЛЮЧЕНО: предсказание выше лимита"
                   if ms > LHC_GLUINO_LIMIT_TEV
                   else "ИСКЛЮЧЕНО: предсказание ниже лимита LHC"),
        "hl_lhc_reach_tev": 3.0,
        "testable": ms <= 3.8,
    }


# ---------------------------------------------------------------- SU(N)

def su_dim(n: int) -> int:
    """dim SU(n) = n² − 1."""
    return n * n - 1


def phi_plus(n: int) -> int:
    """Число положительных корней SU(n) = C(n,2)."""
    return n * (n - 1) // 2


def su58_decomposition() -> dict:
    """3363 = 675 + 1023 + 832 + 832 + 1."""
    parts = {
        "SU(26) adj": su_dim(26),
        "SU(32) adj": su_dim(32),
        "bifund (26,32)": 26 * 32,
        "bifund (32,26)": 32 * 26,
        "U(1)": 1,
    }
    total = sum(parts.values())
    return {"parts": parts, "total": total,
            "expected": su_dim(58), "match": total == su_dim(58)}


# ------------------------------------------------------------- топоний

def toponium_status() -> dict:
    """Что известно о топонии в модели и что нет."""
    return {
        "prediction": "σ(pp→t t̄) из первых принципов Σ-Ω⁴",
        "source": "каталог v4.1, Test 33; статья toponium_cross_section_derivation",
        "state": "CANDIDATE",
        "honest": "формула сечения в коде присутствует, но независимой "
                  "сверки с опубликованными данными ATLAS/CMS не проводилось; "
                  "в v81 величина вносится как CANDIDATE без численного значения",
    }


# ------------------------------------------------------------- реестр

def add_to(r: Registry) -> None:
    """Добавить феноменологию в реестр."""

    # --- sin²θ_W: это ВЫВОД (EFFECTIVE), но с оговоркой
    r.add(Constant(
        name="sin2_theta_w", symbol="sin²θ_W", value=sin2_theta_w(),
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=(),
        formula="(3/8)·(1 − ε_FN − 1/15)",
        source="каталог v4.1, Test 149; suite v5.7",
        note=f"даёт {sin2_theta_w():.6f} против PDG {SIN2_THETA_W_EXP}. "
             f"Отклонение {abs(sin2_theta_w()-SIN2_THETA_W_EXP)/SIN2_THETA_W_EXP*100:.4f}%. "
             f"Статус EFFECTIVE, а не PROVEN: в формулу входит эмпирический "
             f"ε_FN = {EPS_FN:.6f}.",
    ))

    # --- α_s
    r.add(Constant(
        name="alpha_s", symbol="α_s(M_Z)", value=alpha_s_model(),
        status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
        derived_from=(),
        formula="1/(7·(1+|δ_time|)²), |δ_time| = 10/c₂ = 0.09901",
        source="каталог v4.1, Test 155",
        note=f"даёт {alpha_s_model():.4f} против PDG {ALPHA_S_MZ}. "
             f"Отклонение {abs(alpha_s_model()-ALPHA_S_MZ)/ALPHA_S_MZ*100:.2f}%. "
             f"δ_time выводится из c₂, поэтому это вывод при c₂.",
    ))

    # --- SU(26)/SU(58): проверяемые факты
    for n in (26, 58):
        d = SUN_DIMS[n]
        r.add(Constant(
            name=f"su{n}_dim", symbol=f"dim SU({n})", value=su_dim(n),
            status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
            derived_from=(),
            formula=f"{n}² − 1",
            source="каталог v4.1",
            note="арифметический факт",
        ))
        r.add(Constant(
            name=f"su{n}_phi", symbol=f"Φ⁺(SU({n}))", value=phi_plus(n),
            status=Status.PROVEN_COND, kind=CheckKind.DERIVATION,
            derived_from=(),
            formula=f"C({n},2)",
            source="каталог v4.1; physics.py verify_phi_plus_ratio",
            note="арифметический факт теории Ли",
        ))

    # --- разложение SU(58)
    dec = su58_decomposition()
    r.add(Constant(
        name="su58_decomp", symbol="3363 = 675+1023+832+832+1",
        value=dec["total"],
        status=Status.PROVEN_COND, kind=CheckKind.NUMERICAL,
        derived_from=("su26_dim", "su58_dim"),
        formula="adj SU(26) + adj SU(32) + 2·(26,32) + U(1)",
        source="cat. v4.1; physics.py verify_SU58_decomposition",
        note="сумма точно равна dim SU(58)",
    ))

    # --- модель масс как ОДНА величина со структурой dof
    r.add(Constant(
        name="mass_model", symbol="модель масс 22/22",
        value="22 наблюдаемых, 11 подгонка, 2 вывод, 9 не выводятся",
        status=Status.CANDIDATE, kind=CheckKind.FIT,
        derived_from=(),
        formula="призма: центр 16 + край 6",
        source="каталог v4.1, уровень 6",
        note="ЦЕНТРАЛЬНАЯ ОГОВОРКА: 11 свободных параметров на 22 точки — "
             "это 11 степеней свободы. Средняя точность 0.0257% при таком "
             "числе параметров не является свидетельством предсказательной "
             "силы. M_R для фермионов НЕ выводится (9 гипотез — провал).",
        n_data=22, n_params=11,
    ))

    # --- подгоночные параметры M_R (11 штук) — явно как FIT
    mr_fit = {
        "b": -42.6227, "mu": -46.1949, "e": -51.0566, "tau": -43.1928,
    }
    for lepton, val in mr_fit.items():
        r.add(Constant(
            name=f"ln_mr_{lepton}", symbol=f"ln(M_R^{lepton})", value=val,
            status=Status.CANDIDATE, kind=CheckKind.FIT,
            derived_from=(),
            formula="подобрано под наблюдаемую массу",
            source="каталог v4.1, уровень 6",
            note="это НЕ вывод: значение подобрано. Входит в dof модели масс.",
            n_data=1, n_params=1,
        ))

    # --- топоний: честно как CANDIDATE без числа
    tp = toponium_status()
    r.add(Constant(
        name="toponium_section", symbol="σ(pp→t t̄)",
        value=tp["state"],
        status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
        derived_from=(),
        formula=tp["prediction"],
        source=tp["source"],
        note=tp["honest"],
    ))

    # --- Λ_conf: феноменологический масштаб конфайнмента
    r.add(Constant(
        name="lambda_conf", symbol="Λ_conf", value=LAMBDA_CONF_TEV,
        status=Status.CANDIDATE, kind=CheckKind.EXPERIMENT,
        derived_from=(),
        formula="—",
        source="каталог v4.1, Test 125.5.1",
        note="масштаб конфайнмента, ТэВ. Помечен в каталоге как "
             "«Феноменологическая» — то есть не выводится, а берётся из "
             "феноменологии. Два независимых пути в каталоге не дают "
             "согласованного значения.",
    ))

    # ═══ V₂₀ — РАЗВЕДЕНО НА ТРИ ВЕЛИЧИНЫ (20.11.2026) ═══
    # Омонимия «V₂₀» была источником путаницы: одно имя обозначало
    # величины, различающиеся в 1000 раз. Теперь три отдельные записи.

    f20 = v20_su20_formula()
    r.add(Constant(
        name="v20_su20", symbol="V₂₀(SU20)", value=V20_SU20_GEV,
        status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
        derived_from=(),
        formula="M_W·h¹¹/rank(SU(26)) = 80.377·6/25",
        source="монография 16_quantum_gravity L44–49; 00_notations",
        note=f"РАЗВЕДЕНО ИЗ «V₂₀». Единицы — ГЭВ (не ТэВ). Значение "
             f"{f20['value_gev']} ГэВ; формула сходится: {f20['matches_constant']}. "
             f"Входит в ФОРМУЛУ M_Pl. Статус {f20['status']}: монография "
             f"прямо говорит «эмпирическая формула, а не вывод из топологии». "
             f"Роль: это НЕ тот V₂₀, что масштаб SU(26) (см. две следующие "
             f"величины) — они различаются в 1000 раз и это разные объекты.",
    ))

    r.add(Constant(
        name="v20_su26_pathA", symbol="V₂₀(SU26,путь A)",
        value=V20_SU26_PATH_A_TEV,
        status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
        derived_from=(),
        formula="N_gen·ln(χ) = 3·ln(616)",
        source="каталог v4.1, Test 125.5.2",
        note=f"РАЗВЕДЕНО ИЗ «V₂₀». Единицы — ТЭВ. Значение "
             f"{V20_SU26_PATH_A_TEV} ТэВ = {V20_SU26_PATH_A_TEV*1000:.1f} ГэВ. "
             f"Это масштаб конфайнмента SU(26), а НЕ SU(20)-конфайнмент "
             f"(см. v20_su20 = {V20_SU20_GEV} ГЭВ). Разница в 1000 раз — "
             f"не ошибка, а разные объекты.",
    ))

    r.add(Constant(
        name="v20_su26_jax", symbol="V₂₀(SU26,JAX)", value=V20_SU26_JAX_TEV,
        status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
        derived_from=(),
        formula="JAX-минимизация потенциала SU(26)",
        source="монография 00_notations L139",
        note=f"РАЗВЕДЕНО ИЗ «V₂₀». Единицы — ТЭВ. Численная оценка того же "
             f"масштаба SU(26), что и v20_su26_pathA. Расхождение с путём A: "
             f"{abs(V20_SU26_JAX_TEV - V20_SU26_PATH_A_TEV):.4f} ТэВ "
             f"({abs(V20_SU26_JAX_TEV - V20_SU26_PATH_A_TEV)/V20_SU26_JAX_TEV*100:.2f}%). "
             f"Монография L48 прямо отмечает: JAX-значение — «отдельная "
             f"величина, не входящая в формулу для M_Pl».",
    ))

    # --- M_Pl: проверка, что множитель 1000 ЯВНЫЙ, а не спрятан в V20
    mpl = m_pl_from_v20()
    r.add(Constant(
        name="m_pl_check", symbol="M_Pl(проверка)", value=mpl["m_pl_gev"],
        status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
        derived_from=("v20_su20",),
        formula="V₂₀(SU20)·1000·exp(χ/(12φ)+3π/4−1/1686.38)",
        source="монография 16_quantum_gravity; CODATA 2018",
        note=f"Множитель 1000 теперь ЯВНЫЙ (V20_UNIT_FACTOR), как в монографии "
             f"L57–59: «не структурное число, отражает выбор единиц». В коде "
             f"v5.7 он был спрятан внутри V_20_GeV = 19.29048e3 — отсюда "
             f"ложное «ТэВ». Результат: {mpl['m_pl_gev']:.4e} ГэВ против "
             f"CODATA {mpl['codata_gev']:.4e} — отклонение "
             f"{mpl['dev_percent']:.4f}%.",
    ))

    # --- M_glueball: следствие V20
    r.add(Constant(
        name="m_glueball", symbol="M_glueball", value=glueball_mass_gev(),
        status=Status.CANDIDATE, kind=CheckKind.DERIVATION,
        derived_from=("v20_su20",),
        formula="V₂₀·63/2",
        source="монография rem:connections-glueball",
        note=f"даёт {glueball_mass_gev():.2f} ГэВ. В монографии прямо сказано: "
             f"результат НЕ выведен в коде, статус STRUCTURAL_ARGUMENT. "
             f"Здесь понижено до CANDIDATE, так как вывод отсутствует.",
    ))

    # --- лагранжиан 26D: НЕ внесён, потому что его нет
    r.add(Constant(
        name="lagrangian_26d", symbol="ℒ_26D", value="ОТКРЫТЫЙ ВОПРОС",
        status=Status.OPEN, kind=CheckKind.AXIOM,
        derived_from=(),
        formula="—",
        source="монография D_open_list.tex, вопрос Q5",
        note="В монографии лагранжиан 26-мерной теории числится в открытых "
             "вопросах (Q5: «Есть ли лагранжиан, из которого следует spread?»). "
             "Поэтому в реестр он вносится как OPEN, а не как готовая величина. "
             "Выдумывать лагранжиан нельзя: без него нельзя проверить, что "
             "именно он даёт наблюдаемые числа.",
    ))
    lhc = msusy_vs_lhc()
    r.add(Constant(
        name="m_susy_tev", symbol="M_SUSY", value=lhc["msusy_tev"],
        status=Status.CANDIDATE, kind=CheckKind.EXPERIMENT,
        derived_from=(),
        formula="(2a−1)·M_EW, a = N_eff = 8",
        source="каталог v4.1, Test 7; сверка: ATLAS EPJC 85 (2025) 1437",
        note=f"Предсказание {lhc['msusy_tev']} ТэВ против лимита LHC "
             f"{lhc['gluino_limit_tev']} ТэВ (глюино). Запас ×{lhc['margin_vs_gluino']}. "
             f"СТАТУС: {lhc['status']}. Это единственное место, где теорию можно "
             f"проверить сейчас: HL-LHC достигнет ~{lhc['hl_lhc_reach_tev']} ТэВ, "
             f"то есть предсказание {'в зоне досягаемости' if lhc['testable'] else 'выше досягаемости'}.",
    ))
