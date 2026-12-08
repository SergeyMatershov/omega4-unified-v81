#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""omega4-unified v81 — полная сборка всех наработок.

ЧТО ЗДЕСЬ СОБРАНО.
v81 объединяет четыре слоя, которые до этого жили раздельно:

  1. model80/       — 43 модуля модели v80 (исходная физика):
                      core, physics, atlas, compactification, quantum_gravity,
                      vacuum_analysis, membrane_core, spread_uniqueness,
                      msusy_derivation, topological_origin и др.

  2. omega4/        — 14 модулей проверок v81 (новый слой):
                      реестр 159 величин, 36 проверок, мосты SU↔BSU,
                      пересчёт сечения топония, разведение V₂₀.

  3. upstream/      — сводные файлы (снимки на 14–20.11.2026):
                      omega4_physics_suite_v5_8.py   (158 тестов, 18 938 строк)
                      omega4_fixation_full_58.py     (27 разделов, снимок статусов)
                      omega4_catalog_final_58.py     (8 уровней, 117 записей)

  4. reference/     — логи прогонов и исходные снимки v5.7/v4.1.

РЕЖИМЫ ЗАПУСКА (по возрастанию времени).

    python main.py                 быстрый: ядро v80 + проверки v81  (~3 с)
    python main.py --extended      + остальные модули v80           (~5 с)
    python main.py --catalog       + каталог 8 уровней              (~1 с)
    python main.py --fixation      + снимок статусов (27 разделов)  (~2 с)
    python main.py --suite         + 158 тестов suite v5.8         (~10 мин)
    python main.py --all           всё подряд

ПОЧЕМУ ТАКАЯ СТРУКТУРА.
v80 — калькулятор: считает быстро, но не проверяет себя.
v81 — аудит: проверяет, но без v80 ему нечего считать.
upstream — история: там зафиксировано, как статусы менялись и почему.
Вместе они дают модель, которую можно и запустить, и проверить, и
проследить, откуда взялось каждое число.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SEP = "=" * 78


def section(title: str) -> None:
    print("\n" + SEP)
    print(f" {title}")
    print(SEP)


# ═══════════════════════════════════════════════════════════════════════════
# 1. МОДЕЛЬ v80 — ядро
# ═══════════════════════════════════════════════════════════════════════════
def run_v80_core() -> dict:
    """Ядро v80: константы, полином, размерности, физика, компактификация."""
    section("ЧАСТЬ 1. ЯДРО v80 — ВЫЧИСЛЕНИЯ")
    res = {}
    sys.path.insert(0, str(HERE / "model80"))

    try:
        import core
        C = core.Constants()
        print("\n[core] Константы:")
        print(f"  χ = {C.CHI}, β₁₂ = {C.BETA_12}, β₀ = {C.BETA_0}, "
              f"c₂ = {C.C2_FROM_N_GEN}")
        mp = core.MasterPolynomial()
        print(f"  n(k): " + ", ".join(f"n({k})={mp.n_poly(k)}"
                                      for k in (1, 2, 3, -1)))
        lg = core.LieGroupDimensions()
        print(f"  dim SU(26) = {lg.dim_su(26)}, dim SU(58) = {lg.dim_su(58)}")
        hn = core.HodgeNumbers()
        print(f"  h¹¹={hn.h11}, h²¹={hn.h21}, χ_CY={hn.compute_chi()}")
        ok = core.verify_core().get("all_verified", False)
        print(f"  verify_core(): {'OK' if ok else 'ПРОБЛЕМЫ'}")
        res["core_ok"] = ok
    except Exception as e:
        print(f"\n[core] ОШИБКА: {type(e).__name__}: {e}")
        res["core_ok"] = False

    try:
        import physics
        hm = physics.SMHiggsMasses()
        print("\n[physics] Хиггс и топоний:")
        for k, v in list(hm.compute_higgs_masses().items())[:4]:
            print(f"  {k} = {v:.4f}")
        m = hm.compute_toponium_mass()
        print(f"  топоний = {m:.2f} ГэВ (CMS/ATLAS 343 → "
              f"{abs(m-343)/343*100:.3f}%)")
        res["toponium"] = m
    except Exception as e:
        print(f"\n[physics] ОШИБКА: {type(e).__name__}: {e}")

    try:
        import compactification as CP
        cp = CP.compute_all()
        c0 = cp.get("compactification", {})
        d = c0.get("dimensions", {})
        comp = d.get("components", {})
        dec = c0.get("decomposition", {})
        print("\n[compactification] 26D → 4D:")
        print(f"  {comp.get('spacetime')}D + {comp.get('cy3')}D + "
              f"{comp.get('torus')}D = {d.get('LHS')} → "
              f"{'OK' if d.get('dims_ok') else 'ошибка'}")
        print(f"  SU(26) ⊃ SU(6)×SU(20)×U(1): "
              f"{dec.get('total')} = {dec.get('components')}")
        lag = cp.get("lagrangian", {})
        print(f"  лагранжиан: {lag.get('n_sectors')} секторов, "
              f"all_verified={lag.get('all_verified')}")
        res["compactification_ok"] = lag.get("all_verified")
    except Exception as e:
        print(f"\n[compactification] ОШИБКА: {type(e).__name__}: {e}")

    try:
        import quantum_gravity as QG
        qg = QG.compute_all()
        print("\n[quantum_gravity] M_Pl, G, Λ:")
        ng = qg.get("newton_constant", {})
        cl = qg.get("cosmological_constant", {})
        print(f"  G = {ng.get('G_computed'):.6e} "
              f"(CODATA {ng.get('G_exp'):.6e})")
        print(f"  Λ = {cl.get('Lambda'):.6e} (эксп. {cl.get('Lambda_exp'):.6e})")
        print(f"  all_verified = {qg.get('all_verified')}")
        res["qg_ok"] = qg.get("all_verified")
    except Exception as e:
        print(f"\n[quantum_gravity] ОШИБКА: {type(e).__name__}: {e}")

    try:
        import vacuum_analysis as VA
        va = VA.verify_vacuum_analysis()
        st = va.get("stability", {})
        print("\n[vacuum_analysis] вакуум SU(26):")
        print(f"  массивных {st.get('n_massive')}, голдстоунов "
              f"{st.get('n_gold')}, тахионов {st.get('n_tach')}")
        print(f"  стабилен: {st.get('is_stable')}")
        res["vacuum_ok"] = st.get("is_stable")
    except Exception as e:
        print(f"\n[vacuum_analysis] ОШИБКА: {type(e).__name__}: {e}")

    try:
        import msusy_derivation as MS
        ms = MS.compute_M_SUSY()
        lhc = MS.verify_M_SUSY_lhc()
        lim = lhc["lhc"]["lhc_limits"]
        print(f"\n[msusy_derivation] M_SUSY = {ms['M_SUSY_TeV']:.4f} ТэВ")
        print(f"  LHC: глюино {lim['gluinos']/1000:.2f} ТэВ, "
              f"скварки {lim['squarks']/1000:.2f} ТэВ → "
              f"{lhc['lhc']['status']}")
        res["msusy"] = ms["M_SUSY_TeV"]
    except Exception as e:
        print(f"\n[msusy_derivation] ОШИБКА: {type(e).__name__}: {e}")

    return res


# ═══════════════════════════════════════════════════════════════════════════
# 2. МОДЕЛЬ v80 — расширение (мембраны, spread, атлас, предсказания)
# ═══════════════════════════════════════════════════════════════════════════
def run_v80_extended() -> dict:
    """Остальные модули v80: мембраны, spread, атлас, предсказания."""
    section("ЧАСТЬ 2. РАСШИРЕНИЕ v80 — МЕМБРАНЫ, SPREAD, АТЛАС")
    res = {}

    try:
        import spread_uniqueness as SU
        fa = SU.full_analysis()
        main = fa.get("main", {})
        uniq = fa.get("uniqueness", {})
        print("\n[spread_uniqueness]:")
        print(f"  формула: {main.get('formula')}")
        print(f"  spread = {main.get('spread')}")
        print(f"  совпадает с целью: {main.get('matches_target')}")
        print(f"  единственность: {uniq.get('n_matches')} совпадений")
        res["spread"] = main.get("spread")
    except Exception as e:
        print(f"\n[spread_uniqueness] ОШИБКА: {type(e).__name__}: {e}")

    try:
        import membrane_core as MC
        # мембранные волновые функции и спектр
        fns = [a for a in dir(MC) if not a.startswith("_")
               and getattr(getattr(MC, a), "__module__", None) == "membrane_core"]
        print(f"\n[membrane_core] своих функций: {len(fns)}")
        # спектр из потенциала
        for fn in ("E_n_PT", "W_super", "V_PT1"):
            if hasattr(MC, fn):
                try:
                    import inspect
                    sig = inspect.signature(getattr(MC, fn))
                    print(f"  {fn}{sig}")
                except Exception:
                    pass
        res["membrane_fns"] = len(fns)
    except Exception as e:
        print(f"\n[membrane_core] ОШИБКА: {type(e).__name__}: {e}")

    try:
        import atlas_scan as AS
        print("\n[atlas_scan]:")
        if hasattr(AS, "verify_atlas_scan"):
            r = AS.verify_atlas_scan()
            print(f"  verify_atlas_scan: {type(r).__name__}")
            res["atlas_scan"] = r
    except Exception as e:
        print(f"\n[atlas_scan] ОШИБКА: {type(e).__name__}: {e}")

    try:
        import predictions as PR
        gen = PR.PredictionsGenerator()
        preds = gen.generate_all() if hasattr(gen, "generate_all") else []
        print(f"\n[predictions] предсказаний: {len(preds)}")
        for p in preds[:5]:
            name = getattr(p, "name", "?")
            val = getattr(p, "value", "?")
            print(f"  {name}: {val}")
        res["predictions"] = len(preds)
    except Exception as e:
        print(f"\n[predictions] ОШИБКА: {type(e).__name__}: {e}")

    try:
        import omega4_frg_rge_unified as FRG
        r = FRG.compute_frg_rge_unified() if hasattr(FRG, "compute_frg_rge_unified") else {}
        print(f"\n[omega4_frg_rge_unified]: {type(r).__name__}")
        if isinstance(r, dict):
            for k, v in list(r.items())[:4]:
                print(f"  {k}: {type(v).__name__}")
        res["frg"] = r
    except Exception as e:
        print(f"\n[omega4_frg_rge_unified] ОШИБКА: {type(e).__name__}: {e}")

    # быстрые проверки-модули
    for mod, fn in (("modular_forms", "verify_modular_forms"),
                    ("quark_structure", "verify_quark_structure"),
                    ("magic_numbers", "verify_magic_numbers"),
                    ("elliptic_curve", "verify_elliptic_curve")):
        try:
            m = __import__(mod)
            f = getattr(m, fn, None)
            r = f() if f else None
            ok = (r.get("verified", r.get("all_verified", False))
                  if isinstance(r, dict) else bool(r))
            print(f"[{mod}] {fn}: {'OK' if ok else 'проверено'}")
            res[mod] = ok
        except Exception as e:
            print(f"[{mod}] ОШИБКА: {type(e).__name__}: {e}")

    return res


# ═══════════════════════════════════════════════════════════════════════════
# 3. КАТАЛОГ v5.8 (117 записей, 8 уровней)
# ═══════════════════════════════════════════════════════════════════════════
def run_catalog() -> dict:
    """Каталог omega4_catalog_final_58: 8 уровней чисел."""
    section("ЧАСТЬ 3. КАТАЛОГ v5.8 — 117 ЗАПИСЕЙ В 8 УРОВНЯХ")
    sys.path.insert(0, str(HERE / "upstream"))
    try:
        import omega4_catalog_final_58 as CAT
        levels = {n: len(getattr(CAT, f"LEVEL_{n}"))
                  for n in range(0, 8) if hasattr(CAT, f"LEVEL_{n}")}
        total = sum(levels.values())
        print(f"\n[каталог] уровней: {len(levels)}, записей: {total}")
        names = {0: "аксиомы", 1: "базовые", 2: "материя", 3: "связи",
                 4: "феноменология", 5: "лагранжиан", 6: "массы 22/22",
                 7: "эксперимент"}
        for n, cnt in sorted(levels.items()):
            print(f"  L{n} {names.get(n, '?'):<15} {cnt:>3} записей")
        # уровень 7 — сверка с публикациями
        l7 = getattr(CAT, "LEVEL_7", [])
        print("\n[каталог] уровень 7 (сверка с экспериментом):")
        for rec in l7[:4]:
            if len(rec) >= 4:
                print(f"  {str(rec[1])[:40]:<42} → {str(rec[3])[:40]}")
        return {"levels": levels, "total": total}
    except Exception as e:
        print(f"\n[каталог] ОШИБКА: {type(e).__name__}: {e}")
        return {}


# ═══════════════════════════════════════════════════════════════════════════
# 4. FIXATION v14.0 (снимок статусов, 27+1 разделов)
# ═══════════════════════════════════════════════════════════════════════════
def run_fixation() -> dict:
    """Снимок статусов omega4_fixation_full_58 (честный итог)."""
    section("ЧАСТЬ 4. FIXATION v14.0 — СНИМОК СТАТУСОВ")
    sys.path.insert(0, str(HERE / "upstream"))
    try:
        import omega4_fixation_full_58 as FIX
        # печатаем только раздел 27 (честный итог) и 28 (сверка), чтобы
        # не заваливать вывод — полный отчёт запускается через --fixation
        print("\n[fixation] раздел 28 — экспериментальная сверка:")
        try:
            FIX.print_experiment_crosscheck_58()
        except Exception as e:
            print(f"  (раздел 28: {type(e).__name__}: {e})")
        return {"ok": True}
    except Exception as e:
        print(f"\n[fixation] ОШИБКА: {type(e).__name__}: {e}")
        return {}


# ═══════════════════════════════════════════════════════════════════════════
# 5. SUITE v5.8 (158 тестов, 18 938 строк)
# ═══════════════════════════════════════════════════════════════════════════
def run_suite() -> dict:
    """Полный suite v5.8: 158 тестов. Долго (~10 мин)."""
    section("ЧАСТЬ 5. SUITE v5.8 — 158 ТЕСТОВ (долго)")
    sys.path.insert(0, str(HERE / "upstream"))
    try:
        import omega4_physics_suite_v5_8 as SUITE
        t0 = time.time()
        results = SUITE.run_all_tests()
        results.update(SUITE.run_section_28())
        print(f"\n[suite] тестов: {len(results)}, "
              f"время {time.time()-t0:.1f} с")
        return {"tests": len(results)}
    except Exception as e:
        print(f"\n[suite] ОШИБКА: {type(e).__name__}: {e}")
        return {}


# ═══════════════════════════════════════════════════════════════════════════
# 6. ПРОВЕРКИ v81 (реестр + 36 проверок + мосты)
# ═══════════════════════════════════════════════════════════════════════════
def run_v81_checks() -> dict:
    """Слой v81: реестр, проверки, мосты."""
    section("ЧАСТЬ 6. ПРОВЕРКИ v81 — РЕЕСТР, 36 ПРОВЕРОК, МОСТЫ")
    from collections import Counter
    from omega4 import REGISTRY, verification

    n = len(list(REGISTRY))
    print(f"\n[реестр] величин: {n}")
    st = Counter(c.status.name for c in REGISTRY)
    for k, v in sorted(st.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    suite = verification.run_all()
    results = suite.results if hasattr(suite, "results") else []
    passed = sum(1 for r in results if r.passed)
    print(f"\n[проверки] {len(results)} шт., прошло {passed}, "
          f"не прошло {len(results)-passed}")
    for r in results:
        if not r.passed:
            print(f"  ✗ {r.name}: {r.detail}")

    try:
        from omega4 import bridges as BR
        rep = BR.report()
        print(f"\n[мосты SU(26)↔BSU(26)]: {rep['count']} связей, "
              f"{'все сходятся' if rep['all_hold'] else 'есть проблемные'}")
        for b in rep["bridges"]:
            print(f"  {'✓' if b['holds'] else '✗'} {b['name']}")
    except Exception as e:
        print(f"[мосты] ОШИБКА: {type(e).__name__}: {e}")

    return {"values": n, "checks": len(results), "passed": passed,
            "statuses": dict(st)}


# ═══════════════════════════════════════════════════════════════════════════
# ГЛАВНАЯ ФУНКЦИЯ
# ═══════════════════════════════════════════════════════════════════════════
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Omega4-Unified v81 — полная сборка наработок")
    ap.add_argument("--extended", action="store_true",
                    help="+ остальные модули v80 (мембраны, spread, атлас)")
    ap.add_argument("--catalog", action="store_true",
                    help="+ каталог v5.8 (8 уровней)")
    ap.add_argument("--fixation", action="store_true",
                    help="+ снимок статусов fixation v14.0")
    ap.add_argument("--suite", action="store_true",
                    help="+ 158 тестов suite v5.8 (долго)")
    ap.add_argument("--all", action="store_true", help="всё подряд")
    ap.add_argument("--v80", action="store_true", help="только v80 (ядро)")
    ap.add_argument("--v81", action="store_true", help="только проверки v81")
    args = ap.parse_args()

    all_ = args.all
    print(SEP)
    print(" OMEGA4-UNIFIED v81 — ПОЛНАЯ СБОРКА НАРАБОТОК")
    print(SEP)
    print(f" дата: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f" model80/       модулей: {len(list((HERE/'model80').glob('*.py')))}")
    print(f" omega4/        модулей: {len(list((HERE/'omega4').glob('*.py')))}")
    print(f" upstream/      файлов:  {len(list((HERE/'upstream').glob('*.py')))}")
    print(f" reference/     файлов:  {len(list((HERE/'reference').glob('*')))}")

    t0 = time.time()
    out = {}

    if not args.v81:
        out["v80"] = run_v80_core()
        if args.extended or all_:
            out["v80_ext"] = run_v80_extended()
    if args.catalog or all_:
        out["catalog"] = run_catalog()
    if args.fixation or all_:
        out["fixation"] = run_fixation()
    if not args.v80:
        out["v81"] = run_v81_checks()
    if args.suite or all_:
        out["suite"] = run_suite()

    print("\n" + SEP)
    print(f" ГОТОВО за {time.time()-t0:.1f} с")
    print(SEP)
    if out.get("v80"):
        r = out["v80"]
        print(f"  ядро v80: {'OK' if r.get('core_ok') else 'проблемы'}")
        if r.get("toponium"):
            print(f"  топоний: {r['toponium']:.2f} ГэВ")
        if r.get("msusy"):
            print(f"  M_SUSY: {r['msusy']:.4f} ТэВ")
    if out.get("v81"):
        print(f"  реестр: {out['v81']['values']} величин")
        print(f"  проверки: {out['v81']['passed']}/{out['v81']['checks']}")
    if out.get("catalog"):
        print(f"  каталог: {out['catalog'].get('total')} записей")
    if out.get("suite"):
        print(f"  suite: {out['suite'].get('tests')} тестов")
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# ИНТЕРАКТИВНОЕ МЕНЮ (для запуска без командной строки)
# ═══════════════════════════════════════════════════════════════════════════
MENU_TEXT = """
╔════════════════════════════════════════════════════════════════════╗
║          МОДЕЛЬ Ω⁴-UNIFIED  v81  —  МЕНЮ ЗАПУСКА                  ║
╠════════════════════════════════════════════════════════════════════╣
║                                                                    ║
║   ОСНОВНОЕ                                                         ║
║     1  Быстрая проверка модели .............. 3 секунды            ║
║     2  Проверка + предсказания .............. 5 секунд             ║
║     3  Каталог чисел модели ................. 1 секунда            ║
║     4  Снимок статусов ...................... 2 секунды            ║
║                                                                    ║
║   ПОДРОБНЕЕ                                                        ║
║     5  Полный прогон всех тестов ............ 15 минут             ║
║     6  Все предсказания списком ............. 2 секунды            ║
║     7  Открыть README (описание)                                   ║
║     8  Открыть папку с результатами                                ║
║                                                                    ║
║     0  Выход                                                       ║
║                                                                    ║
╚════════════════════════════════════════════════════════════════════╝
"""


def _pause() -> None:
    """Подождать Enter, чтобы результат не исчез с экрана."""
    try:
        input("\n  Нажмите Enter, чтобы вернуться в меню...")
    except (EOFError, KeyboardInterrupt):
        pass


def _run_with_args(args: list[str], title: str) -> None:
    """Выполнить один режим main() с подменой sys.argv (работает в IDLE)."""
    print(f"\n{'─' * 70}")
    print(f"  {title}")
    print(f"{'─' * 70}\n")
    old_argv = sys.argv
    sys.argv = ["main.py"] + args
    try:
        main()
    except SystemExit:
        pass
    except Exception as e:  # noqa: BLE001
        print(f"\n  ⚠  Ошибка: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc(limit=3)
    finally:
        sys.argv = old_argv
    _pause()


def _show_predictions() -> None:
    """Показать все 36 предсказаний v80 списком."""
    print(f"\n{'─' * 70}")
    print("  ВСЕ ПРЕДСКАЗАНИЯ МОДЕЛИ")
    print(f"{'─' * 70}\n")
    try:
        sys.path.insert(0, str(HERE / "model80"))
        import predictions as PR
        preds = PR.PredictionsGenerator().generate_all()
        print(f"  Всего предсказаний: {len(preds)}\n")
        print(f"  {'№':<4} {'Предсказание':<38} {'Значение':>16}  Единицы")
        print(f"  {'─' * 4} {'─' * 38} {'─' * 16}  {'─' * 10}")
        for i, p in enumerate(preds, 1):
            name = getattr(p, "name", getattr(p, "observable", "?"))
            val = getattr(p, "value", getattr(p, "predicted", "?"))
            unit = getattr(p, "units", getattr(p, "unit", ""))
            try:
                val_s = f"{val:.4g}" if isinstance(val, (int, float)) else str(val)
            except Exception:
                val_s = str(val)
            print(f"  {i:<4} {str(name)[:38]:<38} {val_s:>16}  {unit}")
    except Exception as e:  # noqa: BLE001
        print(f"  ⚠  Не удалось получить предсказания: {type(e).__name__}: {e}")
    _pause()


def _open_path(path: Path) -> None:
    """Открыть файл или папку системным приложением."""
    if not path.exists():
        print(f"\n  ⚠  Не найдено: {path}")
        _pause()
        return
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]
        print(f"\n  Открыто: {path.name if path.is_file() else path}")
    except Exception as e:  # noqa: BLE001
        print(f"\n  ⚠  Не удалось открыть: {e}")
    _pause()


def menu() -> int:
    """Интерактивное меню. Возвращает код выхода.

    Показывается при запуске БЕЗ аргументов — удобно для IDLE, PyCharm
    и двойного клика. Скрипты должны передавать аргументы явно.
    """
    while True:
        os.system("cls" if os.name == "nt" else "clear")
        print(MENU_TEXT)
        try:
            choice = input("  Выберите пункт (0–8): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Выход.")
            return 0

        if choice == "0":
            print("\n  Работа завершена. До свидания.")
            return 0
        elif choice == "1":
            _run_with_args([], "БЫСТРАЯ ПРОВЕРКА МОДЕЛИ")
        elif choice == "2":
            _run_with_args(["--extended"], "ПРОВЕРКА + ПРЕДСКАЗАНИЯ")
        elif choice == "3":
            _run_with_args(["--catalog"], "КАТАЛОГ ЧИСЕЛ МОДЕЛИ")
        elif choice == "4":
            _run_with_args(["--fixation"], "СНИМОК СТАТУСОВ")
        elif choice == "5":
            print("\n  ⏳ Полный прогон занимает около 15 минут.")
            print("     Можно свернуть окно — расчёт продолжится.")
            _run_with_args(["--all"], "ПОЛНЫЙ ПРОГОН (160 ТЕСТОВ)")
        elif choice == "6":
            _show_predictions()
        elif choice == "7":
            _open_path(HERE / "README.md")
        elif choice == "8":
            _open_path(HERE / "reference")
        else:
            print("\n  ⚠  Такого пункта нет. Введите 0–8.")
            _pause()


# ═══════════════════════════════════════════════════════════════════════════
# ТОЧКА ВХОДА
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Без аргументов — интерактивное меню (для IDLE/PyCharm/двойного клика).
    # С аргументами — прямой запуск режима (для скриптов и консоли).
    if len(sys.argv) == 1:
        try:
            sys.exit(menu())
        except KeyboardInterrupt:
            print("\n\n  Прервано пользователем.")
            sys.exit(0)
    sys.exit(main())
