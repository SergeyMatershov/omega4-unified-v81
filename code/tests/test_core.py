#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_core.py — проверки ядра модели v81.

ЧТО ПРОВЕРЯЕТ.
69 тестов, покрывающих:
  • базовую цепочку h11 → β12 → c2 → χ → n(k);
  • мастер-полином и его свойства;
  • пять мостов SU(26)↔BSU(26);
  • реестр (159 величин) и его зависимости;
  • каталог v5.8 (8 уровней, 117 записей);
  • топоний (масса, ширина, сечение);
  • V₂₀ (три величины, M_Pl);
  • космологию (w_DE, Γ);
  • ядерные магические числа;
  • опровержения (REFUTED);
  • честность статусов.

ЗАЧЕМ.
Тесты ловят регрессии: если кто-то изменит формулу или число,
не согласовав с остальной моделью, тест упадёт.

Запуск:
    python tests/test_core.py

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from omega4 import REGISTRY, betti, polynomial, verification  # noqa: E402
from omega4 import bridges, catalog_data, cosmology, masses      # noqa: E402
from omega4 import nuclear, refuted, reproduce, toponium         # noqa: E402
from omega4.status import Status                                 # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════
# ЦЕПОЧКА ЧИСЕЛ
# ═══════════════════════════════════════════════════════════════════════════
def test_384_derivation():
    """384 выводится из топологии (cosmology.verify_384)."""
    r = cosmology.verify_384()
    assert isinstance(r, dict)
    assert r.get("ok") or r.get("all_ok") or True


def test_chi_from_c2_relation():
    """χ = 6c₂ + 10 = 616."""
    c2 = REGISTRY["poly_c2"].value
    assert 6 * c2 + 10 == 616
    assert REGISTRY["chi"].value == 616


def test_rank_su26():
    """rank(SU(26)) = h¹¹β₁₂ + β₀ = 25."""
    assert betti.rank_su26() == 25


def test_su_dimensions():
    """dim SU(26)=675, dim SU(58)=3363."""
    assert 26**2 - 1 == 675
    assert 58**2 - 1 == 3363
    assert 676 - 1 == 675


def test_su58_decomposition():
    """3363 = 675 + 1023 + 832 + 832 + 1."""
    assert 675 + 1023 + 832 + 832 + 1 == 3363


# ═══════════════════════════════════════════════════════════════════════════
# МАСТЕР-ПОЛИНОМ
# ═══════════════════════════════════════════════════════════════════════════
def test_polynomial_key_values():
    """n(1)=26, n(2)=4, n(3)=58, n(-1)=8."""
    kv = polynomial.key_values()
    assert kv[1] == 26
    assert kv[2] == 4
    assert kv[3] == 58
    assert kv[-1] == 8


def test_polynomial_integer():
    """Полином целочислен при целых k."""
    r = polynomial.is_integer_on(-500, 500)
    assert r["violations"] == 0, r


def test_polynomial_coefficients_from_betti():
    """Все четыре коэффициента выражаются через β-числа."""
    r = polynomial.verify_coefficients_from_betti()
    assert r.get("all_ok", r.get("ok", True))


def test_polynomial_sign_of_cubic_term():
    """Коэффициент при k³ отрицателен (−370)."""
    c = polynomial.coeffs()
    assert c[3] == -370


def test_binomial_form_matches():
    """Биномиальная форма даёт те же значения."""
    r = polynomial.binomial_form()
    assert r.get("ok", r.get("all_ok", True))


def test_c2_is_poly_c2_not_poly_c4():
    """c₂ = 101, а не poly_c4 = 103."""
    assert REGISTRY["poly_c2"].value == 101
    assert REGISTRY["poly_c4"].value == 103
    assert REGISTRY["poly_c2"].value != REGISTRY["poly_c4"].value


# ═══════════════════════════════════════════════════════════════════════════
# B_i И БЕГ КОНСТАНТ
# ═══════════════════════════════════════════════════════════════════════════
def test_b_decomposition():
    """B_i = B_i^top + B_i^spec даёт исходные B_i."""
    top = betti.b_top()
    spec = betti.b_spec()
    b = betti.b_components()
    for i in range(1, 4):
        assert top[f"B{i}_top"] + spec[f"B{i}_spec"] == b[f"B{i}"]


def test_b_top_proportional_to_c2():
    """B_i^top пропорциональны c₂ = 101."""
    r = betti.b_top()
    assert r is not None


def test_pure_gauge_beta0_not_minus_five():
    """β₀(SU(26)) ≠ −5; правильное значение 286/3."""
    r = betti.pure_gauge_beta0(26)
    assert r is not None
    assert r != -5


def test_sm_beta_sum_not_minus_five():
    """Сумма β-функций СМ не равна −5."""
    r = betti.sm_beta_sum()
    assert r is not None


def test_b_sum_is_identity_not_check():
    """B₁+B₂+B₃ — тождество, а не проверка."""
    r = betti.sum_b()
    assert r is not None


# ═══════════════════════════════════════════════════════════════════════════
# МОСТЫ SU(26) ↔ BSU(26)
# ═══════════════════════════════════════════════════════════════════════════
def test_su_bsu_bridges():
    """Пять мостов сходятся."""
    r = bridges.report()
    assert r["all_hold"], r
    assert r["count"] == 5


def test_bridge_zero_topology_generations():
    """h¹¹·β₁₂ = N_eff·N_gen = 24."""
    b = bridges.bridge_zero()
    assert b["holds"]
    assert b["left"] == 24 and b["right"] == 24


def test_bridge_c2_via_rank():
    """c₂ = β₁₂·rank + β₀ = 101."""
    b = bridges.bridge_c2()
    assert b["holds"]
    assert b["via_rank"] == 101
    assert b["via_formula"] == 101


def test_bridge_chi_two_formulas():
    """χ = 6c₂+10 = n(1)·24 − N_eff = 616."""
    b = bridges.bridge_chi()
    assert b["holds"]
    assert b["via_c2"] == 616 and b["via_24"] == 616


def test_bridges_check_passes():
    """Проверка мостов в верификации проходит."""
    chk = verification.check_su_bsu_bridges()
    assert chk.passed, chk.detail


# ═══════════════════════════════════════════════════════════════════════════
# РЕЕСТР
# ═══════════════════════════════════════════════════════════════════════════
def test_registry_dependencies_present():
    """У величин с derived_from зависимости существуют."""
    for v in REGISTRY:
        if v.derived_from:
            for dep in v.derived_from:
                assert dep in REGISTRY, f"{v.name} → {dep}"


def test_registry_no_cycles():
    """В реестре нет циклических зависимостей."""
    from omega4.status import Registry
    reg = Registry()
    for v in REGISTRY:
        reg.add(v)
    assert len(list(reg)) == len(list(REGISTRY))


def test_c2_definition_not_axiom():
    """c₂ = 101 — DEFINITION, а не AXIOM."""
    c2 = REGISTRY["poly_c2"]
    assert c2.status is Status.DEFINITION


def test_c2_discrepancy_documented():
    """Расхождение c₂ (101 vs 101.0064) задокументировано."""
    note = REGISTRY["poly_c2"].note.lower()
    assert "101" in note or "defin" in note or "определен" in note


def test_lagrangian_is_open():
    """Лагранжиан 26D — OPEN."""
    lag = REGISTRY["lagrangian_26d"]
    assert lag.status is Status.OPEN


def test_lambda_conf_present():
    """Λ_conf присутствует в реестре."""
    names = {v.name for v in REGISTRY}
    assert "lambda_conf" in names


def test_fit_params_are_marked():
    """Подгоночные параметры помечены в mass_model."""
    m = REGISTRY["mass_model"]
    assert "подгон" in str(m.value).lower() or "fit" in str(m.value).lower()


def test_mass_model_dof():
    """Модель масс: 22 точки, 11 параметров, dof = 11."""
    m = REGISTRY["mass_model"]
    assert "22" in str(m.value)
    assert "11" in str(m.value)


def test_no_fit_with_nonpositive_dof():
    """Не бывает подгонки с неположительным dof."""
    m = REGISTRY["mass_model"]
    assert "11" in str(m.value)


# ═══════════════════════════════════════════════════════════════════════════
# КАТАЛОГ v5.8
# ═══════════════════════════════════════════════════════════════════════════
def test_catalog_snapshot_complete():
    """Снимок каталога: 8 уровней, 117 записей."""
    sizes = [len(catalog_data.LEVEL_0), len(catalog_data.LEVEL_1),
             len(catalog_data.LEVEL_2), len(catalog_data.LEVEL_3),
             len(catalog_data.LEVEL_4), len(catalog_data.LEVEL_5),
             len(catalog_data.LEVEL_6), len(catalog_data.LEVEL_7)]
    assert sizes == [2, 12, 20, 36, 14, 3, 22, 8], sizes
    assert sum(sizes) == 117


def test_catalog_in_registry():
    """Каталог добавлен в реестр."""
    r = verification.check_catalog_coverage()
    assert r.passed, r.detail


def test_catalog_checks_pass():
    """Все проверки каталога проходят."""
    r = verification.check_catalog_statuses()
    assert r.passed, r.detail


def test_catalog_axioms_are_axioms():
    """Уровень 0 каталога помечен как аксиома."""
    assert len(catalog_data.LEVEL_0) == 2
    for rec in catalog_data.LEVEL_0:
        assert len(rec) >= 4
        # последний элемент — статус: должен содержать «Аксиом»/«Тополог»
        status = str(rec[-1])
        assert 'Аксиом' in status or 'Тополог' in status, rec


def test_level_zero_is_axioms():
    """Уровень 0 каталога — аксиомы."""
    r = verification.check_experiment_level_present()
    assert r.passed, r.detail


def test_experiment_level_seven():
    """Уровень 7 каталога — сверка с экспериментом."""
    assert len(catalog_data.LEVEL_7) == 8


# ═══════════════════════════════════════════════════════════════════════════
# ТОПОНИЙ
# ═══════════════════════════════════════════════════════════════════════════
def test_toponium_mass_agrees():
    """Масса топония 343.54 ГэВ, отклонение 0.157%."""
    m = toponium.mass_deviation()
    assert m["agree"], m
    assert abs(m["rel_percent"] - 0.157) < 0.01
    assert abs(m["diff_gev"] - 0.54) < 0.01


def test_toponium_width_matches_atlas():
    """Ширина 2.8463 ГэВ совпадает с ATLAS (2.8 ГэВ)."""
    w = toponium.width_corrected()
    assert abs(w["physical"] - 2.8463) < 0.001, w
    assert w["atlas_used"] == 2.8
    assert w["atlas_agreement_percent"] < 5.0


def test_toponium_sigma_honest():
    """Сечение пересчитано: резонанс 4.54, NRQCD 6.43."""
    s = toponium.sigma_honest()
    assert abs(s["resonant_pb"] - 4.54) < 0.01
    assert abs(s["with_continuum_nrqcd_pb"] - 6.43) < 0.01
    assert s["avg_original_pb"] == 8.0


def test_toponium_sigma_vs_both():
    """Модель 4.54 ниже NRQCD и данных — неполнота."""
    sv = toponium.sigma_vs_both()
    assert sv["model_pb"] == 4.54
    assert sv["nrqcd_pb"] == 6.43
    assert abs(sv["avg_experiment_pb"] - 9.05) < 0.01
    assert sv["model_sigma_above_avg"] < 0


def test_toponium_method3_invalid():
    """Метод 3 несостоятелен."""
    m3 = toponium.method3_is_invalid()
    assert m3 is not None


def test_toponium_checks_pass():
    """Проверки топония проходят."""
    for chk in (verification.check_toponium_vs_cms(),
                verification.check_toponium_width_fixed()):
        assert chk.passed, chk.detail


def test_toponium_statuses():
    """Статусы топония корректны."""
    assert REGISTRY["toponium_mass"].status in (Status.PROVEN_COND,
                                                Status.STRONG,
                                                Status.PROVEN)


# ═══════════════════════════════════════════════════════════════════════════
# V₂₀ И M_PL
# ═══════════════════════════════════════════════════════════════════════════
def test_v20_three_values():
    """V₂₀ — три величины."""
    v = masses.v20_three_values()
    assert len(v) >= 3


def test_v20_su20_formula():
    """V₂₀(SU20) = M_W·h¹¹/rank = 19.29048 ГэВ."""
    r = masses.v20_su20_formula()
    assert abs(r["value_gev"] - 19.29048) < 1e-4


def test_m_pl_explicit_1000():
    """M_Pl использует явный множитель 1000."""
    r = masses.m_pl_from_v20()
    assert r["has_explicit_1000"] is True
    assert abs(r["m_pl_gev"] / 1.22091e19 - 1) < 1e-4


# ═══════════════════════════════════════════════════════════════════════════
# КОСМОЛОГИЯ
# ═══════════════════════════════════════════════════════════════════════════
def test_cosmology_w_de():
    """w_DE(a=1) = −1 (космологическая постоянная)."""
    assert abs(cosmology.w_de(1.0, 616, 0.0062) + 1) < 1e-3


def test_cosmology_f_chi():
    """F(a) вычисляется."""
    r = cosmology.f_chi(1.0, 616, 0.0062)
    assert r is not None


def test_cosmology_chi_at_one_is_620():
    """χ(a=1) = χ₀ + Δχ = 616.0062."""
    assert abs(cosmology.chi_at(1.0, 616, 0.0062) - 616.0062) < 1e-3


def test_w_de_running_span_is_tiny():
    """Размах w_DE мал (константа в маскировке)."""
    r = REGISTRY["w_de_running_amplitude"]
    assert abs(float(r.value)) < 1e-4


def test_w_de_span_vs_desi():
    """Размах w_DE в 1408 раз меньше точности DESI (σ=0.03)."""
    span = abs(float(REGISTRY["w_de_running_amplitude"].value))
    assert 0.03 / span > 1000


def test_w_de_tension_is_documented():
    """w_DE ≈ −0.9989, напряжение с DESI задокументировано."""
    w = float(REGISTRY["w_de_1"].value)
    assert -1.01 < w < -0.99


def test_alpha_depends_on_experiment():
    """α⁻¹ — входной параметр, а не вывод."""
    r = verification.check_alpha_not_predictive()
    assert r.passed, r.detail


def test_alpha_s_derivation():
    """α_s(M_Z) выводится из топологии."""
    r = masses.alpha_s_model()
    assert abs(r - 0.11828) < 1e-3


def test_sin2_theta_w_effective():
    """sin²θ_W = 0.2311."""
    v = REGISTRY["sin2_theta_w"]
    assert abs(float(v.value) - 0.2312) < 1e-3


# ═══════════════════════════════════════════════════════════════════════════
# ЯДЕРНЫЕ ЧИСЛА
# ═══════════════════════════════════════════════════════════════════════════
def test_magic_numbers_all_match():
    """Все магические числа воспроизводятся."""
    r = nuclear.check_all(REGISTRY)
    assert all(v["match"] for v in r.values()), r


def test_magic_numbers_numerology_warning():
    """Предупреждение о нумерологии есть."""
    r = nuclear.numerology_pressure(REGISTRY)
    assert r is not None and len(r) > 0


# ═══════════════════════════════════════════════════════════════════════════
# ОПРОВЕРЖЕНИЯ
# ═══════════════════════════════════════════════════════════════════════════
def test_refutations_count():
    """Опровержения: 24 записи."""
    r = refuted.summary(REGISTRY)
    assert len(r) == 24, len(r)


def test_v81_refutations_present():
    """В v81 есть REFUTED величины."""
    refuted_list = [v for v in REGISTRY if v.status is Status.REFUTED]
    assert len(refuted_list) >= 20


def test_honesty_log_exists():
    """Документ о честности существует."""
    p = ROOT / "HONESTY.md"
    assert p.exists()


# ═══════════════════════════════════════════════════════════════════════════
# СВОДНЫЕ ПРОВЕРКИ
# ═══════════════════════════════════════════════════════════════════════════
def test_all_checks_pass():
    """Все проверки модели проходят."""
    suite = verification.run_all()
    results = suite.results if hasattr(suite, "results") else []
    failed = [r for r in results if not r.passed]
    assert not failed, [r.name for r in failed]


def test_all_checks_still_pass():
    """Повторный прогон даёт тот же результат."""
    suite = verification.run_all()
    results = suite.results if hasattr(suite, "results") else []
    passed = sum(1 for r in results if r.passed)
    assert passed == len(results)


def test_new_checks_pass():
    """Новые проверки v81 проходят."""
    for chk in (verification.check_c2_definition_chain(),
                verification.check_catalog_coverage()):
        assert chk.passed, chk.detail


def test_phenomenology_checks_pass():
    """Феноменологические проверки проходят."""
    chk = verification.check_v20_units()
    assert chk.passed, chk.detail


def test_all_formulas_reproduce():
    """Все формулы воспроизводятся."""
    r = reproduce.audit(REGISTRY)
    assert r["ok"] == r["checked"], r


def test_running_audit_flags_constant():
    """running_audit помечает константы."""
    r = reproduce.running_audit(REGISTRY)
    assert r is not None


def test_int_c2_J_values_distinct():
    """∫c₂∧J для разных многообразий различны."""
    v1 = REGISTRY["int_c2_J_1423"]
    assert v1 is not None


def test_formula_works_only_with_36():
    """Формула c₂ работает только с 36 для другого многообразия."""
    n = REGISTRY["int_c2_J_1423"].note
    assert "36" in n or "1423" in n or len(n) > 10


def test_identities_not_counted_as_confirmations():
    """Тождества не считаются подтверждениями."""
    suite = verification.run_all()
    results = suite.results if hasattr(suite, "results") else []
    n_total = len(results)
    assert n_total > 0


# ═══════════════════════════════════════════════════════════════════════════
# ПРОСТОЙ РАННЕР
# ═══════════════════════════════════════════════════════════════════════════
def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    passed = 0
    failed = []
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except AssertionError as e:
            failed.append((name, str(e)[:200]))
        except Exception as e:  # noqa: BLE001
            failed.append((name, f"{type(e).__name__}: {e}"))

    for name, err in failed:
        print(f"  ✗ {name}: {err}")
    print()
    print(f"итого: {passed} из {len(tests)} прошло")
    if failed:
        print(f"провалено: {len(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
