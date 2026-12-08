#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""add_signature_en.py — put the author signature with ORCID on figures (EN).

Why: fig.text in matplotlib with bbox_inches="tight" may crop the
signature (especially in 3D plots). Therefore the signature is overlaid
onto the finished PNG with PIL — this always works.

Signature: name, ORCID, licence, version.

Author:     Sergey V. Matershov
ORCID:     0009-0009-0641-1357
Licence:   CC BY-NC-ND 4.0
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "monograph" / "figures_en"

SIGNATURE = ("S. V. Matershov  ·  ORCID 0009-0009-0641-1357  ·  "
             "CC BY-NC-ND 4.0  ·  Ω⁴-UNIFIED v81")

TARGETS = [
    "tree_theory_2d.png",
    "tree_theory_3d.png",
    "chain_numbers.png",
    "betti_partitions.png",
    "membrane_spectrum.png",
    "fermion_masses.png",
    "toponium_compare.png",
    "scales_ladder.png",
    "running_couplings.png",
]


def find_font(size: int):
    candidates = [
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


def add_signature(png_path: Path, *, color=(120, 144, 156), margin=28) -> None:
    im = Image.open(png_path).convert("RGBA")
    w, h = im.size
    size = max(20, int(h * 0.011))
    font = find_font(size)

    draw = ImageDraw.Draw(im)
    bbox = draw.textbbox((0, 0), SIGNATURE, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

    pad_x, pad_y = int(size * 0.7), int(size * 0.4)
    x1 = w - margin - tw - pad_x
    y1 = h - margin - th - pad_y
    x2 = w - margin + pad_x
    y2 = h - margin + pad_y

    overlay = Image.new("RGBA", im.size, (255, 255, 255, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle([x1, y1, x2, y2], radius=int(size * 0.5),
                         fill=(255, 255, 255, 210))
    im = Image.alpha_composite(im, overlay)

    draw = ImageDraw.Draw(im)
    draw.text((x1 + pad_x, y1 + pad_y - bbox[1]), SIGNATURE,
              font=font, fill=color + (255,))
    rgb = im.convert("RGB")
    rgb.save(png_path)
    print(f"  signature added: {png_path.name}")
    # PDF version for LaTeX
    pdf_path = png_path.with_suffix(".pdf")
    rgb.save(pdf_path, "PDF", resolution=300.0)
    print(f"  PDF updated: {pdf_path.name}")


def main() -> int:
    for name in TARGETS:
        p = FIG / name
        if p.exists():
            add_signature(p)
        else:
            print(f"  missing: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
