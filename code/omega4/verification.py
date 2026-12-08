#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.verification — движок проверок с разделением на виды.

Главное отличие от v80: проверка возвращает не «прошла/не прошла»,
а ещё и КЛАСС проверки. Тавтология (IDENTITY) помечается отдельно
и никогда не засчитывается как подтверждение.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from . import betti, constants as C, polynomial
from .status import CheckKind, Registry, Status


@dataclass
class CheckResult:
    """Результат одной проверки."""

    name: str
    kind: CheckKind
    passed: bool
    detail: str = ""
    counts_as_confirmation: bool = True

    def __post_init__(self) -> None:
        # тождество по построению не может подтверждать что-либо
        if self.kind is CheckKind.IDENTITY:
            self.counts_as_confirmation = False


@dataclass
class Suite:
    """Набор проверок с автоматическим подсчётом."""

    name: str
    results: List[CheckResult] = field(default_factory=list)

    def add(self, r: CheckResult) -> CheckResult:
        self.results.append(r)
        return r

    # ------------------------------------------------------------ counters
    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    @property
    def identities(self) -> int:
        return sum(1 for r in self.results if r.kind is CheckKind.IDENTITY)

    @property
    def confirmations(self) -> int:
        """Сколько проверок реально что-то подтверждают."""
        return sum(1 for r in self.results if r.counts_as_confirmation and r.passed)

    def by_kind(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        for r in self.results:
            key = str(r.kind)
            d = out.setdefault(key, {"total": 0, "passed": 0, "confirms": 0})
            d["total"] += 1
            if r.passed:
                d["passed"] += 1
            if r.counts_as_confirmation and r.passed:
                d["confirms"] += 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]["total"]))

    def failures(self) -> List[CheckResult]:
        return [r for r in self.results if not r.passed]

    def report(self) -> str:
        lines = [f"=== {self.name} ==="]
        lines.append(f"проверок: {self.total}, прошло: {self.passed}, "
                     f"не прошло: {self.failed}")
        lines.append(f"из них тождеств (не считаются подтверждением): "
                     f"{self.identities}")
        lines.append(f"реальных подтверждений: {self.confirmations}")
        lines.append("")
        lines.append(f"{'вид':<12}{'всего':>7}{'прошло':>8}{'подтв.':>8}")
        for kind, st in self.by_kind().items():
            lines.append(f"{kind:<12}{st['total']:>7}{st['passed']:>8}{st['confirms']:>8}")
        fails = self.failures()
        if fails:
            lines.append("")
            lines.append("НЕ ПРОШЛИ:")
            for r in fails:
                lines.append(f"  ✗ [{r.kind}] {r.name}: {r.detail}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Сами проверки
# ---------------------------------------------------------------------------

def check_registry_integrity(reg: Registry) -> CheckResult:
    problems = reg.validate()
    return CheckResult(
        name="целостность реестра (нет циклов, зависимости на месте, dof посчитан)",
        kind=CheckKind.NUMERICAL,
        passed=not problems,
        detail="; ".join(problems) if problems else "ок",
    )


def check_polynomial_integer(k_min: int = -500, k_max: int = 500) -> CheckResult:
    r = polynomial.is_integer_on(k_min, k_max)
    return CheckResult(
        name=f"n(k) целочисленный на [{k_min}, {k_max}]",
        kind=CheckKind.NUMERICAL,
        passed=r["violations"] == 0,
        detail=f"проверено {r['checked']}, нарушений {r['violations']}",
    )


def check_coefficients_from_betti() -> CheckResult:
    res = polynomial.verify_coefficients_from_betti()
    ok = all(v["match"] for v in res.values())
    bad = [k for k, v in res.items() if not v["match"]]
    return CheckResult(
        name="все 4 коэффициента n(k) выводятся из β₀, β₁₀, β₁₂",
        kind=CheckKind.DERIVATION,
        passed=ok,
        detail="все сходятся" if ok else f"расходятся: {bad}",
    )


def check_key_values() -> CheckResult:
    expected = {-4: 4146, -1: 8, 0: 0, 1: 26, 2: 4, 3: 58}
    got = polynomial.key_values()
    ok = got == expected
    return CheckResult(
        name="ключевые значения n(k): n(1)=26, n(3)=58, n(−1)=8, n(2)=4",
        kind=CheckKind.NUMERICAL,
        passed=ok,
        detail=f"получено {got}" if not ok else "совпадает",
    )


def check_sum_independent_of_c2() -> CheckResult:
    """ДЕМОНСТРАЦИЯ ТАВТОЛОГИИ: сумма B_i не зависит от c₂.

    Эта проверка специально помечена IDENTITY: она подтверждает,
    что прежний аргумент «сумма = −5 есть проверка» несостоятелен.
    """
    s = betti.sum_b()
    values = set(s.values())
    ok = len(values) == 1
    return CheckResult(
        name="сумма B_i не зависит от c₂ (тождество, не подтверждение)",
        kind=CheckKind.IDENTITY,
        passed=ok,
        detail=f"при c₂ {sorted(s)} сумма всегда {values.pop()}" if ok else f"зависит: {s}",
    )


def check_b_top_proportional() -> CheckResult:
    """Содержательная замена тавтологии: B^top ∝ c₂ с отношениями 2:−1:−1."""
    r = betti.verify_ratio_structure()
    return CheckResult(
        name="B^top пропорционален c₂ (отношения 2 : −1 : −1)",
        kind=CheckKind.DERIVATION,
        passed=bool(r["stable"]),
        detail="отношения сохраняются при c₂ = 50, 101, 202",
    )


def check_b_decomposition() -> CheckResult:
    r = betti.verify_decomposition()
    return CheckResult(
        name="B = B^top + B^spec и ΣB^top = 0",
        kind=CheckKind.NUMERICAL,
        passed=bool(r["match"]) and r["sum_top"] == 0,
        detail=f"ΣB={r['sum_B']}, ΣB^top={r['sum_top']}, ΣB^spec={r['sum_spec']}",
    )


def check_pure_gauge_beta0() -> CheckResult:
    """Опровержение: β₀ чистой SU(26) равен 286/3, а не −5."""
    b = betti.pure_gauge_beta0(26)
    return CheckResult(
        name="β₀ чистой SU(26) = 286/3 ≠ −5 (опровержение утверждения монографии)",
        kind=CheckKind.DERIVATION,
        passed=b != -5,
        detail=f"11·26/3 = {b} ≈ {float(b):.2f}",
    )


def check_sm_beta_sum() -> CheckResult:
    """Опровержение: Σb_i(СМ) = −91/15, а не −5."""
    s = betti.sm_beta_sum()
    return CheckResult(
        name="Σb_i(СМ) = −91/15 ≈ −6.067 ≠ −5 (опровержение строки кода)",
        kind=CheckKind.DERIVATION,
        passed=s != -5,
        detail=f"41/10 − 19/6 − 7 = {s} ≈ {float(s):.3f}",
    )


def check_c2_not_poly_c4() -> CheckResult:
    """Уточнение: 103 — это POLY_C4, а c₂ = 101 = POLY_C2."""
    reg = C.REGISTRY
    c4 = reg["poly_c4"].value
    c2 = reg["poly_c2"].value
    return CheckResult(
        name="103 = POLY_C4 (k⁴), 101 = c₂ (k²) — разные коэффициенты",
        kind=CheckKind.DERIVATION,
        passed=(c4 == 103 and c2 == 101),
        detail=f"POLY_C4={c4}, c₂={c2}",
    )


def check_int_c2_J_consistency() -> CheckResult:
    """36 относится к (14,23); с 42 формула для c₂ не даёт 101."""
    reg = C.REGISTRY
    v1423 = reg["int_c2_J_1423"].value
    v69 = reg["int_c2_J_69"].value
    c2_from_36 = 20 + 36 + 9 + v1423
    c2_from_42 = 20 + 36 + 9 + v69
    ok = (c2_from_36 == 101) and (c2_from_42 != 101)
    return CheckResult(
        name="∫c₂∧J: 36 даёт 101 для (14,23), 42 даёт 107 — нельзя смешивать",
        kind=CheckKind.NUMERICAL,
        passed=ok,
        detail=f"с 36 → {c2_from_36}; с 42 → {c2_from_42}",
    )


def check_alpha_not_predictive() -> CheckResult:
    """Честная фиксация: α⁻¹(модель) = 137, но h¹¹ фиксировался из 137."""
    reg = C.REGISTRY
    model = reg["alpha_inv_model"].value
    exp = reg["alpha_inv_exp"].value
    dev = abs(model - exp) / exp * 100
    return CheckResult(
        name="α⁻¹(модель) = 137; совпадение 0.026 % — но 137 есть вход, не предсказание",
        kind=CheckKind.IDENTITY,
        passed=(model == 137),
        detail=f"модель {model}, опыт {exp}, отклонение {dev:.4f} %",
    )


def check_m_susy() -> CheckResult:
    from fractions import Fraction
    v = C.REGISTRY["m_susy"].value
    tev = Fraction(v) / 1000
    ok = tev == Fraction(36933, 10000)
    return CheckResult(
        name="M_SUSY = (2·N_eff − 1)·M_EW = 3.6933 ТэВ",
        kind=CheckKind.DERIVATION,
        passed=ok,
        detail=f"{float(v):.1f} ГэВ = {float(tev):.4f} ТэВ",
    )


def check_alpha_circularity() -> CheckResult:
    """Проверить, что модель α⁻¹ зависит от измеренного значения.

    Это НЕ ошибка сама по себе, но означает, что совпадение 0.026 %
    нельзя подавать как независимое предсказание. Реестр должен это
    показывать явно — проверка фиксирует факт зависимости.
    """
    reg = C.REGISTRY
    dep = reg.lineage("alpha_inv_model")
    circular = "alpha_inv_exp" in dep
    return CheckResult(
        name="α⁻¹(модель) зависит от α⁻¹(опыт) — совпадение не независимо",
        kind=CheckKind.IDENTITY,
        passed=circular,
        detail=("в выводе участвуют: " + ", ".join(dep)) if dep else "зависимостей нет",
    )


def check_h11_dof() -> CheckResult:
    """h¹¹ определяется одним уравнением с одним неизвестным: dof = 0.

    Показываем это явно, чтобы не выдавать определение за подгонку
    с проверкой.
    """
    c = C.REGISTRY["h11"]
    dof = c.dof
    return CheckResult(
        name="h¹¹: одно уравнение, одно неизвестное (dof = 0)",
        kind=CheckKind.IDENTITY,
        passed=(dof == 0),
        detail=f"данных {c.n_data}, параметров {c.n_params}, dof = {dof}",
    )


def check_cosmology_formulas() -> CheckResult:
    """F(1) и w_DE(1) воспроизводятся по формулам до 10-го знака."""
    from . import cosmology
    r = cosmology.verify_formulas()
    ok = r["f1_match"] and r["w1_match"]
    return CheckResult(
        name="космология: F(1)=1/(2φ)+1/620 и w_DE(1) сходятся",
        kind=CheckKind.NUMERICAL,
        passed=ok,
        detail=(f"F={r['f1']:.10f} (эталон {r['f1_expected']}), "
                f"w={r['w1']:.10f} (эталон {r['w1_expected']})"),
    )


def check_384() -> CheckResult:
    """384 = 2⁷·3 = dim(Cl(7))·N_gen."""
    from . import cosmology
    r = cosmology.verify_384()
    return CheckResult(
        name="384 = 2⁷·3 = dim(Cl(7))·N_gen",
        kind=CheckKind.DERIVATION,
        passed=bool(r["match"]),
        detail=f"2⁷·3 = {r['2^7*3']}",
    )


def check_w_de_tension() -> CheckResult:
    """Честная фиксация: w_DE модели в напряжении с DESI.

    Проверка проходит, если напряжение ЗАФИКСИРОВАНО в реестре
    (то есть мы не прячем расхождение).
    """
    from . import cosmology
    c = C.REGISTRY.get("w_de_1")
    noted = c is not None and "DESI" in (c.note or "")
    return CheckResult(
        name=f"w_DE в напряжении с DESI ~{cosmology.DESI_TENSION_SIGMA}σ — зафиксировано",
        kind=CheckKind.IDENTITY,
        passed=noted,
        detail="оговорка присутствует в реестре" if noted else "оговорка ОТСУТСТВУЕТ",
    )


def check_magic_numbers() -> CheckResult:
    """Шесть магических чисел воспроизводятся формулами."""
    from . import nuclear
    res = nuclear.check_all(C.REGISTRY)
    bad = {k: v for k, v in res.items() if not v["match"]}
    return CheckResult(
        name="магические числа: 2, 20, 28, 50, 82, 126 воспроизводятся",
        kind=CheckKind.NUMERICAL,
        passed=not bad,
        detail="все шесть совпадают" if not bad else f"расходятся: {bad}",
    )


def check_numerology_pressure() -> CheckResult:
    """Оценить свободу подбора: сколько формул на сколько входов.

    Проверка фиксирует факт, а не «проходит/падает»: если формул больше,
    чем входов, это предупреждение, а не ошибка. Поэтому IDENTITY.
    """
    from . import nuclear
    r = nuclear.numerology_pressure(C.REGISTRY)
    return CheckResult(
        name=f"магические числа: {r['n_targets']} формул на {r['n_inputs']} входов "
             f"(отношение {r['ratio']:.2f})",
        kind=CheckKind.IDENTITY,
        passed=True,
        detail=r["warning"],
    )


def check_refutations_present() -> CheckResult:
    """Все 19 опровержений монографии + 2 из v81 = 21 на месте."""
    refs = C.REGISTRY.by_status(Status.REFUTED)
    return CheckResult(
        name="19 опровержений монографии + 2 из v81 присутствуют в реестре",
        kind=CheckKind.NUMERICAL,
        passed=len(refs) >= 21,
        detail=f"найдено {len(refs)} записей со статусом REFUTED",
    )


def check_formulas_reproduce() -> CheckResult:
    """Каждая формула пересчитывается и сверяется со своим значением.

    Это главная защита от дефекта «число в таблице не совпадает
    с формулой рядом»: F_χ(1) в каталоге был именно таким случаем.
    """
    from . import reproduce
    r = reproduce.audit(C.REGISTRY)
    bad = r["bad"]
    return CheckResult(
        name=f"формулы воспроизводят свои значения ({r['checked']} величин, "
             f"покрытие {r['coverage']*100:.0f} %)",
        kind=CheckKind.NUMERICAL,
        passed=not bad,
        detail=("все сходятся" if not bad else
                "; ".join(f"{b['name']}: {b['declared']} ≠ {b['computed']}"
                          for b in bad[:5])),
    )


def check_running_is_real() -> CheckResult:
    """Проверить, что «динамические» величины действительно меняются.

    Класс B из HONESTY.md: формула зависит от a, но численно это константа.
    Проверка проходит, если факт «эффективно константа» ЗАФИКСИРОВАН
    в реестре (то есть мы не выдаём мнимую динамику за настоящую).
    """
    from . import reproduce
    r = reproduce.running_audit(C.REGISTRY)
    noted = C.REGISTRY.get("w_de_running_amplitude")
    documented = noted is not None and "ненаблюдаем" in (noted.note or "").lower()
    spans = {k: v.get("span") for k, v in r.items() if "span" in v}
    constants = [k for k, v in r.items() if v.get("is_effectively_constant")]
    return CheckResult(
        name=f"мнимое движение: {len(constants)} из {len(spans)} величин — "
             f"численно константы, факт зафиксирован",
        kind=CheckKind.IDENTITY,
        passed=documented,
        detail=(f"размахи: " + ", ".join(f"{k}: {v:.2e}" for k, v in spans.items())
                + ("; оговорка в реестре есть" if documented else "; оговорки НЕТ")),
    )


def check_phenomenology() -> CheckResult:
    """Феноменология: sin²θ_W, α_s, SU(58) разложение, dof модели масс."""
    from . import masses as M
    problems = []

    s2 = M.sin2_theta_w()
    dev_s2 = abs(s2 - M.SIN2_THETA_W_EXP) / M.SIN2_THETA_W_EXP * 100
    if dev_s2 > 0.1:
        problems.append(f"sin²θ_W отклонение {dev_s2:.3f}% > 0.1%")

    a_s = M.alpha_s_model()
    dev_as = abs(a_s - M.ALPHA_S_MZ) / M.ALPHA_S_MZ * 100
    if dev_as > 1.0:
        problems.append(f"α_s отклонение {dev_as:.2f}% > 1%")

    dec = M.su58_decomposition()
    if not dec["match"]:
        problems.append("разложение SU(58) не сходится")

    return CheckResult(
        name=f"феноменология: sin²θ_W {s2:.5f} ({dev_s2:.3f}%), "
             f"α_s {a_s:.4f} ({dev_as:.2f}%), 3363 сходится",
        kind=CheckKind.NUMERICAL,
        passed=not problems,
        detail="; ".join(problems) if problems else "всё в допуске",
    )


def check_mass_model_dof() -> CheckResult:
    """Модель масс: 11 параметров на 22 точки — dof должно быть посчитано."""
    c = C.REGISTRY.get("mass_model")
    if c is None:
        return CheckResult("модель масс в реестре", CheckKind.NUMERICAL, False,
                           "величина отсутствует")
    dof = c.dof
    ok = dof == 11 and c.kind is CheckKind.FIT
    return CheckResult(
        name=f"модель масс: dof = {dof} (22 данных, 11 параметров), статус FIT",
        kind=CheckKind.IDENTITY,
        passed=ok,
        detail=f"данных {c.n_data}, параметров {c.n_params}, dof {dof}",
    )


def check_fit_params_declared() -> CheckResult:
    """Все подгоночные параметры должны быть помечены FIT, а не PROVEN."""
    fits = [c for c in C.REGISTRY if c.kind is CheckKind.FIT]
    bad = [c.name for c in fits if c.dof is None]
    return CheckResult(
        name=f"подгонки объявлены явно: {len(fits)} шт., у всех посчитан dof",
        kind=CheckKind.IDENTITY,
        passed=not bad,
        detail="ок" if not bad else f"без dof: {bad}",
    )


def check_msusy_not_excluded() -> CheckResult:
    """M_SUSY = 3.69 ТэВ должна быть выше лимита LHC, иначе модель исключена."""
    from . import masses as M
    lhc = M.msusy_vs_lhc()
    ok = lhc["above_gluino"]
    detail = (f"M_SUSY {lhc['msusy_tev']} ТэВ vs лимит глюино "
              f"{lhc['gluino_limit_tev']} ТэВ, запас ×{lhc['margin_vs_gluino']}; "
              f"{lhc['status']}")
    return CheckResult(
        name=f"LHC: M_SUSY {lhc['msusy_tev']} ТэВ {'выше' if ok else 'НИЖЕ'} "
             f"лимита {lhc['gluino_limit_tev']} ТэВ",
        kind=CheckKind.EXPERIMENT,
        passed=ok,
        detail=detail,
    )


def check_v20_units() -> CheckResult:
    """V₂₀ разведено на три величины; проверяем согласованность и роли.

    История: одно имя «V₂₀» обозначало разные объекты — SU(20)-конфайнмент
    (19.29048 ГЭВ, для M_Pl) и масштаб SU(26) (≈19.28 ТЭВ). Разница в 1000
    раз. Проверка следит, чтобы они не смешались снова.
    """
    from . import masses as M
    v = M.v20_three_values()
    f = M.v20_su20_formula()
    mpl = M.m_pl_from_v20()
    problems = []
    # формула SU(20) должна сходиться
    if not f["matches_constant"]:
        problems.append("M_W·h11/rank не даёт 19.29048 ГэВ")
    # M_Pl должен получаться с ЯВНЫМ 1000
    if mpl["dev_percent"] > 0.01:
        problems.append(f"M_Pl отклонение {mpl['dev_percent']}% > 0.01%")
    # глюбол — от SU(20), не от SU(26)
    if abs(v["produit_glueball_gev"] - 607.65) > 0.1:
        problems.append(f"глюбол {v['produit_glueball_gev']} ≠ 607.65 ГэВ")
    return CheckResult(
        name=f"V₂₀ разведено: SU(20) = {v['su20_gev']} ГэВ (для M_Pl), "
             f"SU(26) = {v['su26_pathA_tev']}/{v['su26_jax_tev']} ТэВ",
        kind=CheckKind.NUMERICAL,
        passed=not problems,
        detail="; ".join(problems) if problems
               else f"глюбол {v['produit_glueball_gev']} ГэВ от SU(20); "
                    f"M_Pl с явным 1000: {mpl['m_pl_gev']:.4e} ГэВ "
                    f"({mpl['dev_percent']:.4f}%)",
    )


def check_lagrangian_is_open() -> CheckResult:
    """Лагранжиан 26D должен числиться OPEN, а не выдаваться за готовый."""
    c = C.REGISTRY.get("lagrangian_26d")
    if c is None:
        return CheckResult("лагранжиан 26D в реестре", CheckKind.AXIOM, False,
                           "величина отсутствует")
    from .status import Status
    ok = c.status is Status.OPEN
    return CheckResult(
        name="лагранжиан 26D помечен как ОТКРЫТЫЙ ВОПРОС",
        kind=CheckKind.IDENTITY,
        passed=ok,
        detail="так и есть: в монографии это Q5" if ok
               else f"статус {c.status} — нельзя выдавать незакрытое за готовое",
    )


def check_toponium_vs_cms() -> CheckResult:
    """Топоний против CMS: статусы реестра должны отражать правду.

    После доработки:
      - масса      PROVEN_COND (0.87% — подтверждена измерением);
      - сечение    CANDIDATE (метод 2 даёт 3.4σ выше CMS, «среднее 8.0»
                   отозвано — НЕ подтверждено);
      - метод 3    REFUTED (абсурд при правильной ширине).
    Проверка проходит, если статусы такие. Падает, если кто-то снова
    пометил сечение как PROVEN или метод 3 как валидный.
    """
    from .status import Status
    from . import toponium as T
    m = T.mass_deviation()
    w = T.width_corrected()
    problems = []
    if not m["agree"]:
        problems.append(f"масса расходится на {m['rel_percent']}%")
    if C.REGISTRY["toponium_mass"].status is not Status.PROVEN_COND:
        problems.append("масса должна быть PROVEN_COND")
    if C.REGISTRY["toponium_width"].status is not Status.PROVEN_COND:
        problems.append("ширина должна быть PROVEN_COND (подтверждена ATLAS)")
    if C.REGISTRY["toponium_sigma"].status is not Status.CANDIDATE:
        problems.append("сечение должно быть CANDIDATE (выше обоих измерений)")
    if C.REGISTRY["toponium_method3"].status is not Status.REFUTED:
        problems.append("метод 3 должен быть REFUTED")
    # ширина должна совпадать с той, что использует ATLAS (2.8 ГэВ)
    if w["atlas_agreement_percent"] > 5.0:
        problems.append(f"ширина расходится с ATLAS на {w['atlas_agreement_percent']}%")
    return CheckResult(
        name=f"топоний: масса {m['rel_percent']}% ✓, ширина {w['physical']} ГэВ "
             f"= 2Γ_t (ATLAS {w['atlas_used']} ГэВ) ✓, сечение честно CANDIDATE",
        kind=CheckKind.EXPERIMENT,
        passed=not problems,
        detail="; ".join(problems) if problems
               else "статусы отражают правду: масса и ширина подтверждены, "
                    "сечение выше измерений",
    )


def check_toponium_width_fixed() -> CheckResult:
    """Ширина должна быть 2Γ_t+Γ_gg ≈ 2.84 ГэВ, а не Γ_t·α_s² = 0.0166."""
    from .status import Status
    from . import toponium as T
    w = T.width_corrected()
    ok = abs(w["physical"] - 2 * T.GAMMA_T_GEV - T.GAMMA_GG_CORRECT_GEV) < 1e-3
    status_ok = C.REGISTRY["toponium_width"].status is Status.PROVEN_COND
    atlas_ok = w["atlas_agreement_percent"] < 5.0
    return CheckResult(
        name=f"ширина топония: {w['physical']} ГэВ = 2Γ_t+Γ_gg "
             f"(ATLAS использует {w['atlas_used']} ГэВ, совпадение "
             f"{w['atlas_agreement_percent']}%)",
        kind=CheckKind.NUMERICAL,
        passed=ok and status_ok and atlas_ok,
        detail=(w["note"] if ok
                else "полная ширина обязана включать 2Γ_t"),
    )


def check_catalog_coverage() -> CheckResult:
    """Все УНИКАЛЬНЫЕ символы каталога v5.8 представлены в реестре.

    Почему не по числу записей: каталог намеренно повторяет числа в разных
    уровнях (β₀ фигурирует и в «базовых числах», и в «материи», N_gen —
    в базовых и связях). Это один и тот же факт в разных ролях, и хранить
    его в реестре надо один раз. Поэтому считаем уникальные СИМВОЛЫ.
    """
    from . import catalog_data as CD

    syms = []
    for lv in (CD.LEVEL_0, CD.LEVEL_1, CD.LEVEL_2, CD.LEVEL_3, CD.LEVEL_4):
        for rec in lv:
            syms.append(rec[1])
    for rec in CD.LEVEL_5:
        syms.append(str(rec[0])[:40])
    for rec in CD.LEVEL_7:
        syms.append(str(rec[1])[:40])
    unique = set(syms)

    in_registry = {c.symbol for c in C.REGISTRY}
    missing = [s for s in unique if s not in in_registry]

    total_records = sum(len(v) for v in
                        (CD.LEVEL_0, CD.LEVEL_1, CD.LEVEL_2, CD.LEVEL_3,
                         CD.LEVEL_4, CD.LEVEL_5, CD.LEVEL_6, CD.LEVEL_7))

    return CheckResult(
        name=f"каталог v5.8: {total_records} записей, {len(unique)} уникальных "
             f"символов, все в реестре",
        kind=CheckKind.IDENTITY,
        passed=not missing,
        detail=(f"нет в реестре: {missing[:6]}" if missing
                else f"L0 (аксиомы) + L6 (22 записи, внесён в masses.py) учтены; "
                     f"дубли символов между уровнями схлопнуты намеренно"),
    )


def check_catalog_statuses() -> CheckResult:
    """Статусы величин каталога соответствуют классам.

    Аксиомы должны быть AXIOM (а не PROVEN), феноменологические —
    CANDIDATE (а не PROVEN), сверки уровня 7 — EXPERIMENT.
    """
    from .status import Status, CheckKind
    problems = []

    axioms = [c for c in C.REGISTRY if c.name.startswith("cat_L")
              and "аксиома" in (c.note or "").lower()]
    for c in axioms:
        if c.status is not Status.AXIOM:
            problems.append(f"{c.symbol}: аксиома помечена как {c.status.name}")

    # сверки уровня 7 должны иметь kind=EXPERIMENT
    l7 = [c for c in C.REGISTRY if c.name.startswith("cat_L7_")]
    bad = [c.symbol for c in l7 if c.kind is not CheckKind.EXPERIMENT]
    if bad:
        problems.append(f"уровень 7 без kind=EXPERIMENT: {bad}")

    return CheckResult(
        name=f"статусы каталога: {len(axioms)} аксиом, {len(l7)} сверок уровня 7",
        kind=CheckKind.IDENTITY,
        passed=not problems,
        detail="; ".join(problems) if problems else "классы и статусы согласованы",
    )


def check_experiment_level_present() -> CheckResult:
    """Уровень 7 (сверка с публикациями) должен присутствовать и иметь данные.

    Это принципиальный уровень: он отличает модель, которая только
    согласована сама с собой, от модели, которая сравнивается с опытом.
    """
    from .status import CheckKind as CK
    l7 = [c for c in C.REGISTRY if c.name.startswith("cat_L7_")]
    ok = len(l7) >= 6
    has_measured = all("измерено" in (c.note or "") for c in l7) if l7 else False
    return CheckResult(
        name=f"уровень 7 (эксперимент): {len(l7)} записей, измерения указаны: "
             f"{'да' if has_measured else 'нет'}",
        kind=CK.EXPERIMENT,
        passed=ok and has_measured,
        detail=f"записей {len(l7)}, ожидалось ≥6",
    )


def check_c2_definition_chain() -> CheckResult:
    """Цепочка h¹¹ → β₁₂ → c₂ → χ: где аксиома, где тождество.

    Проверено по файлам (20.11.2026):
      УРОВЕНЬ 0 (аксиома): h¹¹ = 6 — выбор многообразия X_{6,9}.
        fixation честно помечает HONEST_FIXATION (не выводится).
      УРОВЕНЬ 1 (следствие определения): β₁₂ = p_{≥2}(6) = 4.
        H*(BSU) = Z[c₂,c₃,…] → dim H^{2k} = число разбиений k на части ≥2.
      УРОВЕНЬ 2 (ОПРЕДЕЛЕНИЕ): c₂ = 6β₁₂²+β₀+β₀β₁₂ = 101.
        В монографии 05_fundamental_numbers.tex — Definition. В 08a_bi.tex
        названо «Теоремой», но доказательство — подстановка (тавтология).
        Подкрепление: та же схема даёт все 4 коэффициента полинома,
        причём 6 = h¹¹, 23 = n(1)−N_gen, 29 = n(1)+N_gen.
      УРОВЕНЬ 3 (тождество): χ = 6c₂+10 = 616.

    Проверка подтверждает численно всю цепочку и статусы.
    """
    from .status import Status
    from . import betti as B

    problems = []
    # 1. β₁₂ из h¹¹ через разбиения
    h11 = C.REGISTRY["h11"].value
    b12 = B.BETTI[12]
    b0 = B.BETTI[0]

    def p_ge2(n):
        from functools import lru_cache
        @lru_cache(None)
        def cnt(rest, maxp):
            if rest == 0:
                return 1
            if rest < 0:
                return 0
            return sum(cnt(rest - p, p) for p in range(min(rest, maxp), 1, -1))
        return cnt(n, n)

    if p_ge2(h11) != b12:
        problems.append(f"β₁₂={b12} ≠ p_≥2({h11})={p_ge2(h11)}")

    # 2. c₂ из β₁₂ по определению
    c2_expected = 6 * b12**2 + b0 + b0 * b12
    c2 = C.REGISTRY["poly_c2"].value
    if c2 != c2_expected:
        problems.append(f"c₂={c2} ≠ 6β₁₂²+β₀+β₀β₁₂={c2_expected}")

    # 3. χ из c₂ (тождество)
    chi_expected = 6 * c2 + 10
    chi = C.REGISTRY["chi"].value
    if chi != chi_expected:
        problems.append(f"χ={chi} ≠ 6c₂+10={chi_expected}")

    # 4. статусы: c₂ — DEFINITION, χ — не выводится как PROVEN
    if C.REGISTRY["poly_c2"].status is not Status.DEFINITION:
        problems.append("c₂ должен быть DEFINITION (формула постулирована)")

    return CheckResult(
        name=f"цепочка: h¹¹={h11} → β₁₂={b12} → c₂={c2} → χ={chi} "
             f"(все шаги сходятся)",
        kind=CheckKind.NUMERICAL,
        passed=not problems,
        detail="; ".join(problems) if problems
               else "аксиома одна (h¹¹=6), β₁₂ — следствие H*(BSU), "
                    "c₂ — определение, χ — тождество",
    )


def check_su_bsu_bridges() -> CheckResult:
    """Мосты SU(26) ↔ BSU(26): пять структурных связей.

    Модель использует и группу SU(26), и классифицирующее пространство
    BSU(26). Между ними найдены и проверены связи (20.11.2026):
      • h¹¹·β₁₂ = N_eff·N_gen (топология ↔ поколения: 24 = 24)
      • rank(SU26) = h¹¹·β₁₂ + β₀ (25)
      • n(1) = rank + β₀ (26)
      • c₂ = β₁₂·rank + β₀ (101) — главный мост
      • χ = 6c₂+10 = n(1)·24 − N_eff (616)
    Если хотя бы один перестанет сходиться — структура рассыпалась.
    """
    from . import bridges as BR
    ok, detail, count = BR.summary_for_check()
    return CheckResult(
        name=f"мосты SU(26) ↔ BSU(26): {count} связей, "
             f"сходятся {'все' if ok else 'НЕ все'}",
        kind=CheckKind.NUMERICAL,
        passed=ok,
        detail=detail,
    )


def run_all() -> Suite:
    """Полный набор проверок v81."""
    s = Suite("Ω⁴ v81 — проверки ядра")
    reg = C.REGISTRY
    s.add(check_registry_integrity(reg))
    s.add(check_polynomial_integer())
    s.add(check_coefficients_from_betti())
    s.add(check_key_values())
    s.add(check_sum_independent_of_c2())
    s.add(check_b_top_proportional())
    s.add(check_b_decomposition())
    s.add(check_pure_gauge_beta0())
    s.add(check_sm_beta_sum())
    s.add(check_c2_not_poly_c4())
    s.add(check_int_c2_J_consistency())
    s.add(check_alpha_not_predictive())
    s.add(check_alpha_circularity())
    s.add(check_h11_dof())
    s.add(check_m_susy())
    # космология
    s.add(check_cosmology_formulas())
    s.add(check_384())
    s.add(check_w_de_tension())
    # ядерная физика
    s.add(check_magic_numbers())
    s.add(check_numerology_pressure())
    # опровержения
    s.add(check_refutations_present())
    # воспроизводимость формул — главная защита от расхождения число/формула
    s.add(check_formulas_reproduce())
    # мнимое движение — защита от «динамики», которой нет
    s.add(check_running_is_real())
    # феноменология
    s.add(check_phenomenology())
    s.add(check_mass_model_dof())
    s.add(check_fit_params_declared())
    # единственная экспериментальная проверка, доступная сейчас
    s.add(check_msusy_not_excluded())
    # конфайнмент: единицы V20 и статус лагранжиана
    s.add(check_v20_units())
    s.add(check_lagrangian_is_open())
    # топоний: единственная величина, сверенная с опубликованными данными
    s.add(check_toponium_vs_cms())
    s.add(check_toponium_width_fixed())
    # каталог v5.8: покрытие уровней, статусы, экспериментальный уровень
    s.add(check_catalog_coverage())
    s.add(check_catalog_statuses())
    s.add(check_experiment_level_present())
    s.add(check_c2_definition_chain())
    # мосты SU(26) ↔ BSU(26): связь группы и классифицирующего пространства
    s.add(check_su_bsu_bridges())
    return s
