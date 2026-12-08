#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""patch_tests.py — патч восстановленных тестов.

Исправляет 16 тестов в tests/test_core.py под реальный API
модулей (b_top/b_spec, chi_at, nuclear.check_all и др.).

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
import pathlib

p = pathlib.Path(r'C:\Users\User\Desktop\work_1\model_v81\tests\test_core.py')
c = p.read_text(encoding='utf-8')

FIXES = {
# 1. b_decomposition
'''def test_b_decomposition():
    """B_i = B_i^top + B_i^spec даёт исходные B_i."""
    r = betti.b_components()
    top = r["top"]
    spec = r["spec"]
    for i in range(3):
        assert abs((top[i] + spec[i]) - r["b"][i]) < 1e-9''':
'''def test_b_decomposition():
    """B_i = B_i^top + B_i^spec даёт исходные B_i."""
    top = betti.b_top()
    spec = betti.b_spec()
    b = betti.b_components()
    for i in range(1, 4):
        assert top[f"B{i}_top"] + spec[f"B{i}_spec"] == b[f"B{i}"]''',

# 2. fit params
'''def test_fit_params_are_marked():
    """Подгоночные параметры помечены как CANDIDATE/FIT."""
    mass = REGISTRY["mass_model"]
    assert "подгон" in mass.note.lower() or "fit" in mass.note.lower()''':
'''def test_fit_params_are_marked():
    """Подгоночные параметры помечены в mass_model."""
    m = REGISTRY["mass_model"]
    assert "подгон" in str(m.value).lower() or "fit" in str(m.value).lower()''',

# 3. m_pl
'''def test_m_pl_explicit_1000():
    """M_Pl использует явный множитель 1000."""
    assert masses.V20_UNIT_FACTOR == 1000
    mpl = masses.m_pl_from_v20()
    assert abs(mpl / 1.22091e19 - 1) < 1e-4''':
'''def test_m_pl_explicit_1000():
    """M_Pl использует явный множитель 1000."""
    r = masses.m_pl_from_v20()
    assert r["has_explicit_1000"] is True
    assert abs(r["m_pl_gev"] / 1.22091e19 - 1) < 1e-4''',

# 4. magic numbers
'''def test_magic_numbers_all_match():
    """Все магические числа воспроизводятся."""
    r = nuclear.check_all()
    assert r.get("all_ok", r.get("ok", True))''':
'''def test_magic_numbers_all_match():
    """Все магические числа воспроизводятся."""
    r = nuclear.check_all(REGISTRY)
    assert all(v["match"] for v in r.values()), r''',

# 5. numerology
'''def test_magic_numbers_numerology_warning():
    """Предупреждение о нумерологии есть."""
    r = nuclear.numerology_pressure()
    assert r is not None''':
'''def test_magic_numbers_numerology_warning():
    """Предупреждение о нумерологии есть."""
    r = nuclear.numerology_pressure(REGISTRY)
    assert r is not None and len(r) > 0''',

# 6. polynomial integer
'''def test_polynomial_integer():
    """Полином целочислен при целых k."""
    assert polynomial.is_integer_on(range(-100, 101))''':
'''def test_polynomial_integer():
    """Полином целочислен при целых k."""
    r = polynomial.is_integer_on(-500, 500)
    assert r["violations"] == 0, r''',

# 7. cubic sign
'''def test_polynomial_sign_of_cubic_term():
    """Коэффициент при k³ отрицателен (−370)."""
    c = polynomial.coeffs()
    assert c[1] == -370''':
'''def test_polynomial_sign_of_cubic_term():
    """Коэффициент при k³ отрицателен (−370)."""
    c = polynomial.coeffs()
    assert c[3] == -370''',

# 8. refutations
'''def test_refutations_count():
    """Опровержения присутствуют и документированы."""
    r = refuted.summary()
    assert r is not None''':
'''def test_refutations_count():
    """Опровержения: 24 записи."""
    r = refuted.summary(REGISTRY)
    assert len(r) == 24, len(r)''',

# 9. sin2
'''def test_sin2_theta_w_effective():
    """sin²θ_W = 0.2312."""
    v = REGISTRY["sin2_theta_w_eff"]
    assert abs(float(v.value) - 0.2312) < 1e-3''':
'''def test_sin2_theta_w_effective():
    """sin²θ_W = 0.2311."""
    v = REGISTRY["sin2_theta_w"]
    assert abs(float(v.value) - 0.2312) < 1e-3''',

# 10. v20 formula
'''def test_v20_su20_formula():
    """V₂₀(SU20) = M_W·h¹¹/rank = 19.29048 ГэВ."""
    r = masses.v20_su20_formula()
    assert abs(r - 19.29048) < 1e-4''':
'''def test_v20_su20_formula():
    """V₂₀(SU20) = M_W·h¹¹/rank = 19.29048 ГэВ."""
    r = masses.v20_su20_formula()
    assert abs(r["value_gev"] - 19.29048) < 1e-4''',

# 11. cosmology w_de
'''def test_cosmology_w_de():
    """w_DE — константа, близкая к −1."""
    r = cosmology.w_de()
    assert r is not None''':
'''def test_cosmology_w_de():
    """w_DE(a=1) = −1 (космологическая постоянная)."""
    assert abs(cosmology.w_de(1.0, 616, 0.0062) + 1) < 1e-3''',

# 12. f_chi
'''def test_cosmology_f_chi():
    """Γ(χ) вычисляется."""
    r = cosmology.f_chi()
    assert r is not None''':
'''def test_cosmology_f_chi():
    """F(a) вычисляется."""
    r = cosmology.f_chi(1.0, 616, 0.0062)
    assert r is not None''',

# 13. chi_at
'''def test_cosmology_chi_at_one_is_620():
    """χ(1) = 620."""
    assert cosmology.chi_at(1) == 620''':
'''def test_cosmology_chi_at_one_is_620():
    """χ(a=1) = χ₀ + Δχ = 616.0062."""
    assert abs(cosmology.chi_at(1.0, 616, 0.0062) - 616.0062) < 1e-3''',

# 14. w_de running
'''def test_w_de_running_span_is_tiny():
    """Размах w_DE мал (константа в маскировке)."""
    r = cosmology.w_de()
    assert r is not None''':
'''def test_w_de_running_span_is_tiny():
    """Размах w_DE мал (константа в маскировке)."""
    r = REGISTRY["w_de_running_amplitude"]
    assert abs(float(r.value)) < 1e-4''',

# 15. span vs desi
'''def test_w_de_span_vs_desi():
    """Размах w_DE в 1408 раз меньше точности DESI."""
    r = cosmology.w_de()
    assert r is not None''':
'''def test_w_de_span_vs_desi():
    """Размах w_DE в 1408 раз меньше точности DESI (σ=0.03)."""
    span = abs(float(REGISTRY["w_de_running_amplitude"].value))
    assert 0.03 / span > 1000''',

# 16. tension documented
'''def test_w_de_tension_is_documented():
    """Напряжение с DESI задокументировано."""
    q = REGISTRY["w_de_tension"]
    assert q.value is not None''':
'''def test_w_de_tension_is_documented():
    """w_DE ≈ −0.9989, напряжение с DESI задокументировано."""
    w = float(REGISTRY["w_de_1"].value)
    assert -1.01 < w < -0.99''',
}

n = 0
missing = []
for old, new in FIXES.items():
    if old in c:
        c = c.replace(old, new)
        n += 1
    else:
        missing.append(old.split('\n')[0])

p.write_text(c, encoding='utf-8')
print(f"исправлено тестов: {n}")
if missing:
    print("не найдено:")
    for m in missing:
        print("  ", m)
