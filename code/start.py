#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""start.py — тонкая обёртка для запуска модели двойным кликом.

Всё меню теперь живёт в main.py (функция menu()). Этот файл нужен только
как «кнопка запуска»: его вызывает ЗАПУСК.bat, и он же удобен для F5 в
IDLE, если открыть именно start.py.

    python start.py        → меню (то же, что python main.py без аргументов)
    python main.py         → меню
    python main.py --all   → сразу полный прогон (без меню)

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
Проект:    Ω⁴-UNIFIED, модель v81 (развитие v80)
Дата:      2026-11-20
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main() -> int:
    """Запустить меню из main.py."""
    try:
        from main import menu
        return menu()
    except KeyboardInterrupt:
        print("\n\n  Прервано пользователем.")
        return 0
    except Exception as e:  # noqa: BLE001
        print(f"\n  ⚠  Не удалось запустить меню: {type(e).__name__}: {e}")
        print("     Попробуйте: python main.py")
        input("\n  Нажмите Enter для выхода...")
        return 1


if __name__ == "__main__":
    sys.exit(main())
