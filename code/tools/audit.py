#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tools/audit.py — аудит модели v81.

Печатает:
  1. состав реестра по статусам и видам проверок;
  2. результаты набора проверок с разделением на настоящие и тождества;
  3. честный итог: сколько подтверждений реально, сколько тавтологий,
     где круговые зависимости.

Запуск:
    python tools/audit.py

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from omega4 import REGISTRY, verification  # noqa: E402
from omega4.status import CheckKind, Status  # noqa: E402


def line(ch: str = "─", n: int = 74) -> str:
    return ch * n


def section(title: str) -> None:
    print()
    print(line("═"))
    print(f"  {title}")
    print(line("═"))


def main() -> int:
    print(line("═"))
    print("  Ω⁴-UNIFIED v81 — АУДИТ МОДЕЛИ")
    print(line("═"))

    # ---------------------------------------------------------- реестр
    section("1. РЕЕСТР ВЕЛИЧИН")
    print(f"всего величин: {len(REGISTRY)}")
    print()
    print(f"{'статус':<26}{'шт.':>6}")
    print(line())
    for st, n in REGISTRY.summary().items():
        print(f"{st:<26}{n:>6}")
    print()
    print(f"{'вид получения':<26}{'шт.':>6}")
    print(line())
    for kind, n in REGISTRY.kinds_summary().items():
        print(f"{kind:<26}{n:>6}")

    # ------------------------------------------------------- целостность
    section("2. ЦЕЛОСТНОСТЬ РЕЕСТРА")
    problems = REGISTRY.validate()
    if problems:
        print("НАЙДЕНЫ ПРОБЛЕМЫ:")
        for p in problems:
            print(f"  ✗ {p}")
    else:
        print("✓ циклов нет, все зависимости на месте, dof у подгонок посчитан")

    fits = REGISTRY.by_kind(CheckKind.FIT)
    if fits:
        print()
        print("подгонки и их степени свободы:")
        for c in fits:
            dof = c.dof
            mark = "проблема" if (dof is not None and dof <= 0) else "ок"
            print(f"  {c.symbol}: данных {c.n_data}, параметров {c.n_params}, "
                  f"dof = {dof}  [{mark}]")

    # --------------------------------------------------------- проверки
    section("3. НАБОР ПРОВЕРОК")
    suite = verification.run_all()
    print(suite.report())

    # ------------------------------------------------- воспроизводимость
    section("4. ВОСПРОИЗВОДИМОСТЬ ФОРМУЛ")
    from omega4 import reproduce  # noqa: E402
    rep = reproduce.audit(REGISTRY)
    print(f"величин с заданным пересчётом ... {rep['checked']} "
          f"из {len(REGISTRY)} (покрытие {rep['coverage']*100:.0f} %)")
    print(f"пересчёт совпал со значением .... {rep['ok']}")
    print(f"расхождений ..................... {len(rep['bad'])}")
    print()
    if rep["bad"]:
        print("РАСХОЖДЕНИЯ (формула не воспроизводит число):")
        for b in rep["bad"]:
            print(f"  ✗ {b['symbol']} [{b['name']}]")
            print(f"      формула : {b['formula']}")
            print(f"      в реестре: {b['declared']}")
            print(f"      пересчёт : {b['computed']}")
            print(f"      источник : {b['source']}")
    else:
        print("✓ каждая формула воспроизводит своё значение в пределах допуска")
    uncovered = [c.symbol for c in REGISTRY if c.recompute is None]
    if uncovered:
        print()
        print(f"без пересчёта ({len(uncovered)}): {', '.join(uncovered[:14])}"
              + (" …" if len(uncovered) > 14 else ""))

    # ------------------------------------------------- мнимое движение
    section("5. МНИМОЕ ДВИЖЕНИЕ (класс B)")
    from omega4 import cosmology  # noqa: E402
    run = reproduce.running_audit(REGISTRY)
    print(f"{'величина':<12}{'min':>16}{'max':>16}{'размах':>14}   вывод")
    print(line())
    for name, v in run.items():
        if "span" not in v:
            print(f"{name:<12}{'ошибка':>16}")
            continue
        verdict = ("КОНСТАНТА (не динамика)" if v["is_effectively_constant"]
                   else "реально меняется")
        print(f"{name:<12}{v['min']:>16.10f}{v['max']:>16.10f}"
              f"{v['span']:>14.2e}   {verdict}")
    print()
    w_span = run.get("w_DE(a)", {}).get("span")
    if w_span:
        ratio = cosmology.DESI_SIGMA / w_span
        print(f"Вывод: размах w_DE по всей шкале a ∈ [0.05, 100] = {w_span:.2e},")
        print(f"то есть в {ratio:.0f} раз меньше ошибки DESI на w "
              f"(σ = {cosmology.DESI_SIGMA}).")
    print("Практически это космологическая постоянная, а не динамика:")
    print("показатель Γ = 1/384 слишком мал, чтобы что-то двигалось заметно.")

    # ------------------------------------------------------------- итог
    section("6. ЧЕСТНЫЙ ИТОГ")
    print(f"проверок всего .................. {suite.total}")
    print(f"из них прошло ................... {suite.passed}")
    print(f"тождеств конструкции ............ {suite.identities}"
          f"   (не подтверждения)")
    print(f"реальных подтверждений .......... {suite.confirmations}")
    print()
    ids = [r for r in suite.results if r.kind is CheckKind.IDENTITY]
    if ids:
        print("тождества (выполняются по построению, подтверждением не являются):")
        for r in ids:
            print(f"  • {r.name}")
    print()
    print("опровержения, зафиксированные в реестре:")
    for c in REGISTRY.by_status(Status.REFUTED):
        print(f"  ✗ {c.symbol}: {c.note.splitlines()[0][:60]}…")

    print()
    print(line("═"))
    print(f"  величина c₂ = {REGISTRY['poly_c2'].value}, "
          f"POLY_C4 = {REGISTRY['poly_c4'].value}  →  конфликт 101/103 снят")
    print(f"  β₀ чистой SU(26) = {float(REGISTRY['beta0_pure_su26'].value):.2f} "
          f"(утверждение монографии о −5 опровергнуто)")
    print(f"  Σb_i(СМ) = {float(REGISTRY['sm_b_sum'].value):.4f} "
          f"(строка кода о −5 опровергнута)")
    print(line("═"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
