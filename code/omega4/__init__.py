#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4 — рабочая модель Ω⁴-UNIFIED v81.

Модули:
    status        — статусы, виды проверок, реестр с защитой от циклов
    constants     — реестр величин (единственный источник истины)
    polynomial    — мастер-полином n(k)
    betti         — числа Бетти, B_i, разложение B_top / B_spec
    verification  — движок проверок

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""

from .status import CheckKind, Constant, Registry, RegistryError, Status
from .constants import REGISTRY, build

__all__ = [
    "Status",
    "CheckKind",
    "Constant",
    "Registry",
    "RegistryError",
    "REGISTRY",
    "build",
]

__version__ = "81.0.0"
