#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audit_comments.py — аудит комментариев и docstring в Python-файлах.

ЧТО ДЕЛАЕТ.
1. Находит файлы без модульного docstring (через AST, не по строке 1).
2. Находит файлы без ORCID/лицензии в шапке.
3. Ищет устаревшие упоминания (v80, TODO/FIXME/XXX, старые числа).
4. Считает плотность комментариев (комментарии / строки кода).
5. Проверяет, что публичные функции/классы имеют docstring.

ЗАЧЕМ.
Комментарии в этом проекте — основа будущего текста статьи.
Поэтому они должны быть полными, актуальными и единообразными.

Автор:     Сергей Викторович Матершов
ORCID:     0009-0009-0641-1357
Лицензия:  CC BY-NC-ND 4.0
"""
from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {"__pycache__", ".git"}

STALE_PATTERNS = [
    (re.compile(r"\bv80\b"), "v80"),
    (re.compile(r"\bTODO\b"), "TODO"),
    (re.compile(r"\bFIXME\b"), "FIXME"),
    (re.compile(r"\bXXX\b"), "XXX"),
    (re.compile(r"\bHACK\b"), "HACK"),
]


@dataclass
class FileStat:
    path: Path
    lines: int = 0
    code_lines: int = 0
    comment_lines: int = 0
    has_module_doc: bool = False
    has_orcid: bool = False
    has_license: bool = False
    public_defs: int = 0
    documented_defs: int = 0
    stale: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def density(self) -> float:
        return self.comment_lines / max(self.code_lines, 1)

    @property
    def doc_coverage(self) -> float:
        return self.documented_defs / max(self.public_defs, 1)


def analyse(path: Path) -> FileStat:
    st = FileStat(path=path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except Exception as e:  # noqa: BLE001
        st.errors.append(f"read: {e}")
        return st

    st.lines = text.count("\n") + 1
    st.has_orcid = "ORCID" in text
    st.has_license = "CC BY-NC-ND" in text

    # --- AST: docstring модуля и defs ---
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        st.errors.append(f"syntax: {e}")
        return st

    st.has_module_doc = ast.get_docstring(tree) is not None

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name.startswith("_"):
                continue
            st.public_defs += 1
            if ast.get_docstring(node):
                st.documented_defs += 1

    # --- строки: код vs комментарии (без строк внутри docstring) ---
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except Exception as e:  # noqa: BLE001
        st.errors.append(f"tokenize: {e}")
        return st

    code_line_nums = set()
    comment_line_nums = set()
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            comment_line_nums.add(tok.start[0])
        elif tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                              tokenize.DEDENT, tokenize.ENDMARKER,
                              tokenize.ENCODING):
            for ln in range(tok.start[0], tok.end[0] + 1):
                code_line_nums.add(ln)

    st.code_lines = len(code_line_nums - comment_line_nums)
    st.comment_lines = len(comment_line_nums - code_line_nums)

    # --- stale ---
    for pat, label in STALE_PATTERNS:
        if pat.search(text):
            st.stale.append(label)

    return st


def main() -> int:
    files = [p for p in sorted(ROOT.rglob("*.py"))
             if not any(part in SKIP_DIRS for part in p.parts)]
    stats = [analyse(p) for p in files]
    bad = [s for s in stats if s.errors]

    total_lines = sum(s.lines for s in stats)
    total_code = sum(s.code_lines for s in stats)
    total_comments = sum(s.comment_lines for s in stats)

    print("=" * 72)
    print(" АУДИТ КОММЕНТАРИЕВ И DOCSTRING")
    print("=" * 72)
    print(f"  файлов:       {len(stats)}")
    print(f"  строк:        {total_lines}")
    print(f"  строк кода:   {total_code}")
    print(f"  комментариев: {total_comments}")
    print(f"  плотность:    {total_comments / max(total_code, 1):.2f}")
    print()

    no_doc = [s for s in stats if not s.has_module_doc]
    print(f"── без модульного docstring: {len(no_doc)}")
    for s in no_doc[:40]:
        print(f"     {s.path.relative_to(ROOT)}")
    if len(no_doc) > 40:
        print(f"     ... ещё {len(no_doc) - 40}")
    print()

    no_orcid = [s for s in stats if not s.has_orcid]
    print(f"── без ORCID: {len(no_orcid)}")
    for s in no_orcid:
        print(f"     {s.path.relative_to(ROOT)}")
    print()

    stale = [s for s in stats if s.stale]
    print(f"── с устаревшими упоминаниями: {len(stale)}")
    for s in stale:
        print(f"     {s.path.relative_to(ROOT)}: {', '.join(s.stale)}")
    print()

    print("── худшая документированность (публичные defs):")
    worst = sorted([s for s in stats if s.public_defs >= 3],
                   key=lambda s: s.doc_coverage)
    for s in worst[:15]:
        print(f"     {s.doc_coverage * 100:5.1f}%  "
              f"{s.documented_defs}/{s.public_defs}  "
              f"{s.path.relative_to(ROOT)}")
    print()

    if bad:
        print(f"── ОШИБКИ ({len(bad)}):")
        for s in bad:
            print(f"     {s.path.relative_to(ROOT)}: {s.errors}")
    else:
        print("── ОШИБОК НЕТ")
    print()

    low = [s for s in stats if s.code_lines > 100 and s.density < 0.05]
    if low:
        print(f"── низкая плотность комментариев (<5%): {len(low)}")
        for s in low[:20]:
            print(f"     {s.density * 100:4.1f}%  {s.path.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
