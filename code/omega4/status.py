#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4.status — статусы величин и реестр с защитой от круговых ссылок.

Главная идея v81: у каждого числа есть явный статус и явный список того,
из чего оно выведено. Движок проверок различает вывод, численную проверку,
тождество конструкции и подгонку — чтобы тавтология не считалась
подтверждением.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Sequence


class Status(str, Enum):
    """Статус величины. Строковые значения совпадают с прежней терминологией."""

    PROVEN = "STRUCTURAL_PROVEN"          # вывод + численно + независимо
    PROVEN_COND = "STRUCTURAL_PROVEN_COND"  # вывод при указанном входе
    DEFINITION = "DEFINITION"             # определено через другие величины
    AXIOM = "AXIOM"                       # принимается без вывода
    STRONG = "STRUCTURAL_STRONG"          # сильное свидетельство, не теорема
    CANDIDATE = "STRUCTURAL_CANDIDATE"    # рабочая гипотеза
    REFUTED = "REFUTED"                   # опровергнуто
    OPEN = "OPEN"                         # открытый вопрос
    METAPHOR = "METAPHOR"                 # метафора, не физика

    def __str__(self) -> str:  # для отчётов
        return self.value


class CheckKind(str, Enum):
    """Каким способом величина получена или проверена.

    IDENTITY — ключевой случай: равенство выполняется тождественно
    по построению и НЕ является подтверждением. Такие проверки
    засчитываются отдельно и печатаются отдельной строкой.
    """

    DERIVATION = "вывод"            # выведено из других величин
    NUMERICAL = "численно"          # посчитано и сверено с числом
    IDENTITY = "тождество"          # выполняется по построению (не проверка!)
    FIT = "подгонка"                # подобрано под данные
    EXPERIMENT = "опыт"             # сравнение с измерением
    AXIOM = "принято"               # принято без обоснования
    DEFINITION = "определение"      # задано через другие величины (соглашение)


@dataclass
class Constant:
    """Одна величина реестра.

    Attributes
    ----------
    name : короткое машинное имя (латиница, без пробелов).
    symbol : как печатать в отчёте.
    value : значение (int/float/str).
    status : Status.
    kind : CheckKind — как получено.
    derived_from : имена величин, использованных при выводе (для проверки
        кругов и для проверки независимости подтверждений).
    formula : человекочитаемая формула вывода.
    source : где зафиксировано (файл, тест, глава).
    note : свободная заметка, включая честные оговорки.
    n_data, n_params : для подгонок — размер данных и число параметров.
    recompute : необязательная функция (registry) -> значение. Если задана,
        аудит пересчитывает величину и сверяет с value: так ловится
        расхождение «формула в документе ≠ число в таблице».
    tol : допуск при сверке пересчёта (для float).
    """

    name: str
    symbol: str
    value: object
    status: Status
    kind: CheckKind
    derived_from: Sequence[str] = field(default_factory=tuple)
    formula: str = ""
    source: str = ""
    note: str = ""
    n_data: Optional[int] = None
    n_params: Optional[int] = None
    checks: List[str] = field(default_factory=list)
    recompute: Optional[Callable[["Registry"], object]] = None
    tol: float = 1e-9

    @property
    def dof(self) -> Optional[int]:
        """Число степеней свободы для подгонки."""
        if self.n_data is None or self.n_params is None:
            return None
        return self.n_data - self.n_params

    def reproduce(self, registry: "Registry"):
        """Пересчитать величину по её собственной формуле.

        Возвращает (ok, computed) или (None, None), если пересчёт не задан.
        """
        if self.recompute is None:
            return None, None
        try:
            got = self.recompute(registry)
        except Exception as e:  # noqa: BLE001
            return False, f"ошибка пересчёта: {type(e).__name__}: {e}"
        if isinstance(got, (int, float)) and isinstance(self.value, (int, float)):
            ok = abs(float(got) - float(self.value)) <= self.tol
        else:
            ok = got == self.value
        return ok, got


class RegistryError(RuntimeError):
    """Ошибка реестра: дубликат, отсутствующая зависимость или цикл."""


class Registry:
    """Хранилище величин с проверкой целостности."""

    def __init__(self) -> None:
        self._items: Dict[str, Constant] = {}

    # ------------------------------------------------------------------ add
    def add(self, c: Constant) -> Constant:
        if c.name in self._items:
            raise RegistryError(f"величина уже зарегистрирована: {c.name}")
        self._items[c.name] = c
        return c

    def add_all(self, items: Sequence[Constant]) -> None:
        for c in items:
            self.add(c)

    # ------------------------------------------------------------- lookup
    def __getitem__(self, name: str) -> Constant:
        try:
            return self._items[name]
        except KeyError:
            raise RegistryError(f"нет величины: {name}") from None

    def get(self, name: str, default=None):
        return self._items.get(name, default)

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items.values())

    def names(self) -> List[str]:
        return sorted(self._items)

    def by_status(self, status: Status) -> List[Constant]:
        return [c for c in self if c.status == status]

    def by_kind(self, kind: CheckKind) -> List[Constant]:
        return [c for c in self if c.kind == kind]

    # --------------------------------------------------------- validation
    def validate(self) -> List[str]:
        """Проверить целостность реестра. Возвращает список проблем."""
        problems: List[str] = []

        for c in self:
            for dep in c.derived_from:
                if dep not in self._items:
                    problems.append(f"{c.name}: зависимость «{dep}» отсутствует в реестре")

        cycle = self.find_cycle()
        if cycle:
            problems.append("циклическая зависимость: " + " → ".join(cycle))

        for c in self:
            if c.kind is CheckKind.FIT and c.dof is None:
                problems.append(
                    f"{c.name}: подгонка без указания n_data/n_params — "
                    f"нельзя посчитать степени свободы"
                )
            # dof = 0 у ОТДЕЛЬНОГО параметра — это норма: один параметр на одну
            # точку. Проблема только при отрицательном dof (параметров больше,
            # чем данных) и только для моделей, а не для одиночных параметров.
            if (c.kind is CheckKind.FIT and c.dof is not None and c.dof < 0
                    and (c.n_data or 0) > 1):
                problems.append(
                    f"{c.name}: подгонка с отрицательным dof = {c.dof} "
                    f"(параметров больше, чем данных)"
                )
        return problems

    def find_cycle(self) -> Optional[List[str]]:
        """Найти цикл в derived_from. Возвращает путь или None."""
        WHITE, GREY, BLACK = 0, 1, 2
        color: Dict[str, int] = {n: WHITE for n in self._items}
        stack: List[str] = []

        def visit(node: str) -> Optional[List[str]]:
            color[node] = GREY
            stack.append(node)
            for dep in self._items[node].derived_from:
                if dep not in self._items:
                    continue
                if color[dep] == GREY:
                    i = stack.index(dep)
                    return stack[i:] + [dep]
                if color[dep] == WHITE:
                    found = visit(dep)
                    if found:
                        return found
            stack.pop()
            color[node] = BLACK
            return None

        for name in self._items:
            if color[name] == WHITE:
                found = visit(name)
                if found:
                    return found
        return None

    # ------------------------------------------------------------ reports
    def summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for c in self:
            out[str(c.status)] = out.get(str(c.status), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def kinds_summary(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for c in self:
            out[str(c.kind)] = out.get(str(c.kind), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: -kv[1]))

    def lineage(self, name: str) -> List[str]:
        """Все входы величины, транзитивно, в порядке обхода."""
        seen: List[str] = []
        stack = list(self[name].derived_from)
        while stack:
            dep = stack.pop(0)
            if dep in seen or dep not in self._items:
                continue
            seen.append(dep)
            stack.extend(self._items[dep].derived_from)
        return seen

    def is_independent_of(self, check_name: str, target_name: str) -> bool:
        """Не зависит ли проверка от самой проверяемой величины.

        Возвращает False, если target входит в вывод проверки
        (значит подтверждение круговое).
        """
        if check_name == target_name:
            return False
        return target_name not in self.lineage(check_name)
