#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.reproduce — пересчёт каждой величины по её собственной формуле.

Зачем: главный дефект прежних версий — число в таблице и формула рядом
могли расходиться (пример: F_χ(1) = 1/(2φ)+1/χ даёт 0.3106403710, а в
каталоге стоит 0.3106298976).

Здесь для каждой величины задана функция пересчёта. Аудит вызывает её
и сверяет с записанным значением. Если расходится — видно сразу.

Подключение: constants.build() в конце вызывает attach(registry).

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Dict

from . import betti, cosmology, nuclear, polynomial
from .status import Registry


def _r(r: Registry, name: str):
    return r[name].value


def _recompute_map() -> Dict[str, Callable[[Registry], object]]:
    """Имя величины → функция пересчёта от реестра."""
    return {
        # --- коэффициенты полинома через числа Бетти
        "poly_c4": lambda r: (6 * _r(r, "beta12") ** 2
                              + _r(r, "beta0") * _r(r, "beta10")
                              + _r(r, "beta0") * _r(r, "beta12")
                              + _r(r, "beta0")),
        "poly_c3": lambda r: 23 * _r(r, "beta12") ** 2 + _r(r, "beta10"),
        "poly_c2": lambda r: (6 * _r(r, "beta12") ** 2 + _r(r, "beta0")
                              + _r(r, "beta0") * _r(r, "beta12")),
        "poly_c1": lambda r: (29 * _r(r, "beta12") ** 2
                              + _r(r, "beta10") * _r(r, "beta12")
                              + _r(r, "beta0") * _r(r, "beta10")
                              + _r(r, "beta0") * _r(r, "beta12")),

        # --- значения полинома
        "n_1": lambda r: polynomial.n_poly(1),
        "n_3": lambda r: polynomial.n_poly(3),
        "n_-1": lambda r: polynomial.n_poly(-1),
        "n_2": lambda r: polynomial.n_poly(2),

        # --- B_i
        "b1": lambda r: Fraction(2 * _r(r, "poly_c2") - 5, 6),
        "b2": lambda r: Fraction(-_r(r, "poly_c2"), 6),
        "b3": lambda r: Fraction(-(_r(r, "poly_c2") + betti.rank_su26()), 6),
        "b_sum": lambda r: (Fraction(2 * _r(r, "poly_c2") - 5, 6)
                            + Fraction(-_r(r, "poly_c2"), 6)
                            + Fraction(-(_r(r, "poly_c2") + betti.rank_su26()), 6)),
        "b1_top": lambda r: Fraction(_r(r, "poly_c2"), 3),
        "b2_top": lambda r: Fraction(-_r(r, "poly_c2"), 6),
        "b3_top": lambda r: Fraction(-_r(r, "poly_c2"), 6),
        "b_sum_top": lambda r: (Fraction(_r(r, "poly_c2"), 3)
                                + Fraction(-_r(r, "poly_c2"), 6)
                                + Fraction(-_r(r, "poly_c2"), 6)),

        # --- космология
        "clifford_384": lambda r: 2**7 * _r(r, "n_gen"),
        "gamma_cosmo": lambda r: cosmology.GAMMA,
        "delta_chi": lambda r: _r(r, "beta12"),
        "chi_a_1": lambda r: cosmology.chi_at(1.0, _r(r, "chi"), _r(r, "beta12")),
        "f_chi_1": lambda r: cosmology.f_chi(1.0, _r(r, "chi"), _r(r, "beta12")),
        "w_de_1": lambda r: cosmology.w_de(1.0, _r(r, "chi"), _r(r, "beta12")),
        "w_de_running_amplitude": lambda r: (
            lambda vals: max(vals) - min(vals))(
            [cosmology.w_de(a, _r(r, "chi"), _r(r, "beta12"))
             for a in cosmology.A_GRID]),
        "chi_from_c2": lambda r: 6 * _r(r, "poly_c2") + 10,

        # --- физика
        "alpha_inv_model": lambda r: _r(r, "poly_c2") + _r(r, "h11") ** 2,
        "m_susy": lambda r: (2 * _r(r, "n_eff") - 1) * Fraction(24622, 100),

        # --- опровержения, которые можно пересчитать
        "beta0_pure_su26": lambda r: Fraction(11 * 26, 3),
        "sm_b_sum": lambda r: Fraction(41, 10) + Fraction(-19, 6) - 7,
    }


def attach(registry: Registry) -> int:
    """Привязать функции пересчёта к величинам реестра.

    Возвращает число привязанных величин.
    """
    mapping = _recompute_map()
    n = 0
    for name, fn in mapping.items():
        c = registry.get(name)
        if c is not None:
            c.recompute = fn
            n += 1

    # магические числа — через модуль nuclear
    magic = nuclear.formulas(registry)
    key_map = {
        "He-4": "magic_he_4",
        "Ca-20": "magic_ca_20",
        "Ni-28": "magic_ni_28",
        "Sn-50": "magic_sn_50",
        "Pb-82": "magic_pb_82",
        "Pb-126": "magic_pb_126",
    }
    for label, spec in magic.items():
        cname = key_map.get(label)
        if cname and registry.get(cname) is not None:
            def make(lbl: str):
                return lambda r: nuclear.formulas(r)[lbl]["value"]
            registry[cname].recompute = make(label)
            n += 1
    return n


def audit(registry: Registry) -> Dict[str, object]:
    """Прогнать пересчёт по всем величинам, где он задан.

    Возвращает: сколько проверено, сколько сошлось, список расхождений.
    """
    checked, ok, bad, skipped = 0, 0, [], 0
    for c in registry:
        if c.recompute is None:
            skipped += 1
            continue
        checked += 1
        good, got = c.reproduce(registry)
        if good:
            ok += 1
        else:
            bad.append({
                "name": c.name,
                "symbol": c.symbol,
                "declared": c.value,
                "computed": got,
                "formula": c.formula,
                "source": c.source,
            })
    return {
        "checked": checked,
        "ok": ok,
        "bad": bad,
        "skipped": skipped,
        "coverage": checked / len(registry) if len(registry) else 0.0,
    }


# ---------------------------------------------------------------------------
# Проверка «мнимого движения»: величина зависит от параметра, но численно
# это константа. Класс B в HONESTY.md.
# ---------------------------------------------------------------------------

A_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0)


def _probes() -> Dict[str, Callable[[Registry], list]]:
    """Величины, зависящие от масштабного фактора a."""
    def w_de_curve(r):
        return [cosmology.w_de(a, _r(r, "chi"), _r(r, "beta12")) for a in A_GRID]

    def chi_curve(r):
        return [cosmology.chi_at(a, _r(r, "chi"), _r(r, "beta12")) for a in A_GRID]

    def f_curve(r):
        return [cosmology.f_chi(a, _r(r, "chi"), _r(r, "beta12")) for a in A_GRID]

    return {"w_DE(a)": w_de_curve, "χ(a)": chi_curve, "F(a)": f_curve}


def running_audit(registry: Registry, threshold: float = 1e-6) -> Dict[str, object]:
    """Для каждой a-зависимой величины измерить реальный размах.

    Если размах ниже threshold — величина численно константа, и подавать
    её как «динамическую» нельзя. Класс B в HONESTY.md.
    """
    out = {}
    for name, fn in _probes().items():
        try:
            curve = fn(registry)
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {e}"}
            continue
        lo, hi = min(curve), max(curve)
        span = hi - lo
        out[name] = {
            "min": lo,
            "max": hi,
            "span": span,
            "relative_span": span / abs(lo) if lo else float("inf"),
            "is_effectively_constant": span < threshold,
            "grid": list(A_GRID),
        }
    return out
