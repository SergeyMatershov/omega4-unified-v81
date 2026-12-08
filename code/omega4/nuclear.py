#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.nuclear — магические числа ядер из базовых чисел модели.

Формулы каталога v4.1 (уровень 2):

    He-4 (2)    = 2·β₀
    Ca-20       = n(1) − h¹¹
    Ni-28       = χ/22,  22 = n(1) − β₁₂
    Sn-50       = n(3) − 2β₁₂
    Pb-82       = n(3) + β₁₂·h¹¹
    Pb-126      = n(3) + 68

ЧЕСТНАЯ ОЦЕНКА (риск нумерологии).
Все шесть формул используют семь различных входных чисел
(β₀, β₁₂, h¹¹, n(1), n(3), χ, 22). Шесть целей из семи входов —
это малое ограничение: подбор формул под известные числа здесь
дёшев. Проверка `numerology_pressure()` считает отношение
числа формул к числу использованных входов и печатает предупреждение.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

from fractions import Fraction

from .status import CheckKind, Constant, Registry, Status

# целевые (экспериментальные) магические числа
MAGIC = {
    "He-4": 2,
    "Ca-20": 20,
    "Ni-28": 28,
    "Sn-50": 50,
    "Pb-82": 82,
    "Pb-126": 126,
}


def formulas(r: Registry) -> dict:
    """Вычислить все шесть формул из величин реестра."""
    b0 = r["beta0"].value
    b12 = r["beta12"].value
    h11 = r["h11"].value
    n1 = r["n_1"].value
    n3 = r["n_3"].value
    chi = r["chi"].value
    norm22 = n1 - b12          # 22 = n(1) − β₁₂

    return {
        "He-4": {"value": 2 * b0, "formula": "2·β₀",
                 "uses": ("beta0",)},
        "Ca-20": {"value": n1 - h11, "formula": "n(1) − h¹¹",
                  "uses": ("n_1", "h11")},
        "Ni-28": {"value": Fraction(chi, norm22), "formula": "χ/(n(1) − β₁₂)",
                  "uses": ("chi", "n_1", "beta12")},
        "Sn-50": {"value": n3 - 2 * b12, "formula": "n(3) − 2·β₁₂",
                  "uses": ("n_3", "beta12")},
        "Pb-82": {"value": n3 + b12 * h11, "formula": "n(3) + β₁₂·h¹¹",
                  "uses": ("n_3", "beta12", "h11")},
        "Pb-126": {"value": n3 + 68, "formula": "n(3) + 68",
                   "uses": ("n_3",)},
    }


def add_to(r: Registry) -> None:
    """Добавить магические числа в реестр."""
    f = formulas(r)

    for name, spec in f.items():
        target = MAGIC[name]
        r.add(Constant(
            name="magic_" + name.replace("-", "_").lower(),
            symbol=f"маг. число {name}",
            value=spec["value"],
            status=Status.CANDIDATE, kind=CheckKind.NUMERICAL,
            derived_from=spec["uses"],
            formula=spec["formula"],
            source="каталог v4.1, уровень 2",
            note=("совпадает с экспериментальным магическим числом "
                  f"{target}. Статус CANDIDATE, а не PROVEN: формула "
                  "подобрана под известное число, независимого предсказания нет."),
        ))


def check_all(r: Registry) -> dict:
    """Сверить все формулы с экспериментом."""
    f = formulas(r)
    out = {}
    for name, spec in f.items():
        got = spec["value"]
        got = int(got) if Fraction(got).denominator == 1 else float(got)
        out[name] = {
            "computed": got,
            "target": MAGIC[name],
            "match": got == MAGIC[name],
            "formula": spec["formula"],
        }
    return out


def numerology_pressure(r: Registry) -> dict:
    """Оценить, насколько свободен подбор формул.

    Чем больше целей и чем меньше различных входов, тем выше риск,
    что совпадения случайны. Возвращает отношение и предупреждение.
    """
    f = formulas(r)
    inputs = set()
    for spec in f.values():
        inputs.update(spec["uses"])
    n_targets = len(f)
    n_inputs = len(inputs)
    ratio = n_targets / n_inputs if n_inputs else float("inf")
    return {
        "n_targets": n_targets,
        "n_inputs": n_inputs,
        "inputs": sorted(inputs),
        "ratio": ratio,
        "warning": (
            "формул больше, чем входов — подбор почти свободен"
            if ratio > 1 else
            "входов больше, чем формул — ограничение слабое, но есть"
        ),
    }
