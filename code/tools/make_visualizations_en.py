#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_visualizations_en.py — английские версии иллюстраций.

Берёт tools/visualizations.py, переводит подписи осей, легенды
и заголовки на английский, сохраняет в tools/visualizations_en.py.
Вывод — monograph/figures_en/.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
import pathlib

src = pathlib.Path(r'C:\Users\User\Desktop\work_1\model_v81\tools\visualizations.py')
dst = pathlib.Path(r'C:\Users\User\Desktop\work_1\model_v81\tools\visualizations_en.py')

c = src.read_text(encoding='utf-8')

# каталог вывода
c = c.replace(
    'OUT = ROOT / "monograph" / "figures"',
    'OUT = ROOT / "monograph" / "figures_en"'
)
# подпись
c = c.replace(
    'SIGNATURE = ("С. В. Матершов  ·  ORCID 0009-0009-0641-1357  ·  "\n             "CC BY-NC-ND 4.0  ·  Ω⁴-UNIFIED v81")',
    'SIGNATURE = ("S. V. Matershov  ·  ORCID 0009-0009-0641-1357  ·  "\n             "CC BY-NC-ND 4.0  ·  Ω⁴-UNIFIED v81")'
)
# заголовок модуля
c = c.replace('"""visualizations.py — набор иллюстраций для понимания теории v81.',
              '"""visualizations_en.py — illustration set for the v81 theory (English).')

REPL = [
    # chain
    ('("$h^{11}=6$", "аксиома", C_AXIOM)', '("$h^{11}=6$", "axiom", C_AXIOM)'),
    ('("$\\\\beta_{12}=4$", "следствие", C_DEF)', '("$\\\\beta_{12}=4$", "consequence", C_DEF)'),
    ('("$c_2=101$", "определение", C_DEF)', '("$c_2=101$", "definition", C_DEF)'),
    ('("$\\\\chi=616$", "следствие", C_TOPO)', '("$\\\\chi=616$", "consequence", C_TOPO)'),
    ('("физика", "$B_i$, $M_{\\\\rm SUSY}$", C_PHYS)', '("physics", "$B_i$, $M_{\\\\rm SUSY}$", C_PHYS)'),
    ('"Один вход — вся числовая структура теории"',
     '"One input — the entire numerical structure of the theory"'),
    ('"$c_2$ — ОПРЕДЕЛЕНИЕ: формула выбрана, но эквивалентна "',
     '"$c_2$ is a DEFINITION: chosen, yet equivalent to "'),
    ('"$c_2=\\\\beta_{12}\\\\cdot{\\\\rm rank}+\\\\beta_0$"',
     '"$c_2=\\\\beta_{12}\\\\cdot{\\\\rm rank}+\\\\beta_0$"'),
    # betti
    ('"Числа Бетти классифицирующего пространства"',
     '"Betti numbers of the classifying space"'),
    ('"Разбиения числа 6 на части $\\\\geq 2$ дают $\\\\beta_{12}(B\\\\mathrm{SU}(26)) = 4$"',
     '"Partitions of 6 into parts $\\\\geq 2$ give $\\\\beta_{12}(B\\\\mathrm{SU}(26)) = 4$"'),
    # membrane
    ('ax1.set_ylabel("Энергия уровня", fontsize=12)',
     'ax1.set_ylabel("Energy level", fontsize=12)'),
    ('"Спектр Пёшля–Теллера: $E_n = a^2-(a-n)^2$, $a=8$"',
     '"Pöschl–Teller spectrum: $E_n = a^2-(a-n)^2$, $a=8$"'),
    ('"Щель между первыми двумя уровнями"', '"Gap between the first two levels"'),
    ('"при $a = N_{\\\\rm eff} = 8$:"', '"at $a = N_{\\\\rm eff} = 8$:"'),
    ('"$M_{\\\\rm SUSY} = \\\\Delta E\\\\cdot M_{\\\\rm EW}"',
     '"$M_{\\\\rm SUSY} = \\\\Delta E\\\\cdot M_{\\\\rm EW}"'),
    ('"предсказание, проверяемое на HL-LHC"',
     '"a prediction testable at the HL-LHC"'),
    ('"Откуда берётся масштаб суперсимметрии"',
     '"Where the supersymmetry scale comes from"'),
    # masses
    ('ax.set_ylabel("Масса, ГэВ (лог. шкала)", fontsize=12)',
     'ax.set_ylabel("Mass, GeV (log scale)", fontsize=12)'),
    ('label="опыт" if x == 0 else None', 'label="experiment" if x == 0 else None'),
    ('label="модель" if x == 0 else None', 'label="model" if x == 0 else None'),
    ('"Иерархия масс фермионов: 5 порядков величины\\n"',
     '"Fermion mass hierarchy: 5 orders of magnitude\\n"'),
    ('"(3-е поколение — калибровка, 1–2 — предсказание)"',
     '"(3rd generation — calibration, 1–2 — prediction)"'),
    ('"третье поколение совпадает точно; лёгкие — в факторе 2–8"',
     '"third generation matches exactly; light ones within a factor 2–8"'),
    # toponium
    ('label="модель")', 'label="model")'),
    ('ax.set_xlabel("Масса, ГэВ", fontsize=11)', 'ax.set_xlabel("Mass, GeV", fontsize=11)'),
    ('ax.set_title("Масса: 0.16 %"', 'ax.set_title("Mass: 0.16 %"'),
    ('ax.set_xlabel("Ширина, ГэВ", fontsize=11)', 'ax.set_xlabel("Width, GeV", fontsize=11)'),
    ('ax.set_title("Ширина: 1.65 %"', 'ax.set_title("Width: 1.65 %"'),
    ('labs = ["модель\\n(резонанс)", "NRQCD\\n(+континуум)", "CMS", "ATLAS"]',
     'labs = ["model\\n(resonance)", "NRQCD\\n(+continuum)", "CMS", "ATLAS"]'),
    ('ax.set_ylabel("Сечение, пб", fontsize=11)',
     'ax.set_ylabel("Cross-section, pb", fontsize=11)'),
    ('ax.set_title("Сечение: неполно"', 'ax.set_title("Cross-section: incomplete"'),
    ('"Топоний: 2 из 3 величин подтверждены двумя экспериментами"',
     '"Toponium: 2 of 3 quantities confirmed by two experiments"'),
    # scales
    ('ax.set_xlabel("Энергия, ГэВ (логарифмическая шкала)", fontsize=12)',
     'ax.set_xlabel("Energy, GeV (logarithmic scale)", fontsize=12)'),
    ('"Лестница масштабов: от массы электрона до планковской"',
     '"Ladder of scales: from the electron mass to the Planck mass"'),
    ('"измерено"', '"measured"'),
    ('"предсказано"', '"predicted"'),
    ('"открыто"', '"open"'),
    ('f"{val:.3g} ГэВ"', 'f"{val:.3g} GeV"'),
    # running
    ('"Коэффициенты бега $B_i$ из топологии ($c_2=101$)"',
     '"Running coefficients $B_i$ from topology ($c_2=101$)"'),
    ('"$B_1=(2c_2-5)/6$,  $B_2=-c_2/6$,  $B_3=-(c_2+25)/6$"',
     '"$B_1=(2c_2-5)/6$,  $B_2=-c_2/6$,  $B_3=-(c_2+25)/6$"'),
]

n = 0
for old, new in REPL:
    if old in c:
        c = c.replace(old, new)
        n += 1
    else:
        print("НЕ НАЙДЕНО:", old[:60])

# остатки русских подписей в set_title/set_xlabel/set_ylabel/text
import re
# строчный перевод оставшихся кириллических строк
remaining = re.findall(r'"([^"\n]*[\u0400-\u04FF][^"\n]*)"', c)
print(f"\nосталось строк с кириллицей: {len(remaining)}")
for r in remaining[:20]:
    print("   ", r[:70])

dst.write_text(c, encoding='utf-8')
print(f"\nзаменено: {n}, файл записан: {dst}")
