#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""patch_registry_cols.py — патч колонок реестра.

Меняет структуру таблицы реестра: убирает колонку имён,
оставляя символ, значение и статус.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
import pathlib

p = pathlib.Path(r'C:\Users\User\Desktop\work_1\model_v81\tools\make_registry_appendix.py')
c = p.read_text(encoding='utf-8')

old_cols = r'lines.append(r"\begin{longtable}{@{}p{2.7cm}p{3.3cm}p{2.5cm}p{4.3cm}@{}}")'
new_cols = r'lines.append(r"\begin{longtable}{@{}p{5.0cm}p{4.5cm}p{4.5cm}@{}}")'
c = c.replace(old_cols, new_cols)

old_head = r'\textbf{Символ} & \textbf{Имя} & \textbf{Значение} & \textbf{Статус} \\'
new_head = r'\textbf{Символ} & \textbf{Значение} & \textbf{Статус} \\'
c = c.replace(old_head, new_head)

old_row = 'lines.append(f"{sym} & {name} & {val} & {st} \\\\\\\\")'
new_row = 'lines.append(f"{sym} & {val} & {st} \\\\\\\\")'
c = c.replace(old_row, new_row)

p.write_text(c, encoding='utf-8')
print("готово")
print("колонки:", new_cols in c)
print("заголовок:", new_head in c)
print("строка:", new_row in c)
