# Ω⁴-UNIFIED v81 — The Topological Origin of Physics

**Author:** Sergey V. Matershov
**ORCID:** [0009-0009-0641-1357](https://orcid.org/0009-0009-0641-1357)
**Version:** v81 (November 2026)
**Licence:** Universal Academic Licence v1.0 (UAL-v1.0); fallback — CC BY-NC-ND 4.0

This repository contains the reference Python implementation of the Ω⁴-UNIFIED model
and its verification suite. The full monograph (seven languages), short articles
(eleven languages), presentations and LaTeX sources are published on Zenodo.

---

## What the model does

The model links the topology of a three-dimensional Calabi–Yau manifold
(Tian–Yau/Z₃, h¹¹ = 6, h²¹ = 9) to observable physics: the running of coupling
constants, the SUSY breaking scale, fermion masses, the toponium mass and width,
gravity and cosmology.

The numerical structure follows one chain:

```
h¹¹ = 6, h²¹ = 9            (axioms)
β₁₂ = p≥2(6) = 4            (partitions of 6 into parts ≥ 2)
c₂ = 6β₁₂² + β₀ + β₀β₁₂ = 101   (definition, consistent with rank)
χ  = 6c₂ + 10 = 616
rank SU(26) = h¹¹β₁₂ + β₀ = 25,  dim SU(26) = 675
```

Key results: five exact bridges between SU(26) and BSU(26); toponium mass 343.54 GeV
(measured 343 GeV, deviation 0.16%); toponium width 2.8463 GeV; M_SUSY = 3.69 TeV
(testable at HL-LHC); 36 testable predictions.

Boundaries are stated plainly: the t-t̄ continuum in the toponium cross-section,
the volumes V_CY and V_T¹⁶ are not fixed, the mass model uses 22 masses with
11 parameters, NEF at r = 3 is open, α⁻¹ = 137 is an input, PMNS is a setup,
κ_ijk (2 of 56) lacks data.

---

## Requirements

Python 3.11+. The core calculations need **no external dependencies**.
For optional figure and document tooling, see `requirements.txt`.

## Run

```
cd code
python main.py          # interactive menu
python start.py         # quick start
```

Quick checks inside the menu:

```
1  Quick model check .......... ~3 s
2  Check + predictions ........ ~5 s
3  Catalogue of model numbers . ~1 s
4  Status snapshot ............ ~2 s
```

## Monograph PDFs

The full monograph is available in seven languages in the docs/ folder:

`
docs/omega4_unified_and_review_v81_ru.pdf   Russian
docs/omega4_unified_and_review_v81_en.pdf   English
docs/omega4_unified_and_review_v81_be.pdf   Belarusian
docs/omega4_unified_and_review_v81_es.pdf   Spanish
docs/omega4_unified_and_review_v81_fr.pdf   French
docs/omega4_unified_and_review_v81_pt.pdf   Portuguese
docs/omega4_unified_and_review_v81_zh.pdf   Chinese
`

Short articles (11 languages), presentations (11 languages) and LaTeX sources are published
on Zenodo: https://doi.org/10.5281/zenodo.24979019
## Verification

The verification suite reproduces every number quoted in the monograph:
69 tests, 159 quantities, 36 checks, 52 formulas, 0 discrepancies.

```
cd code
python tests/test_core.py        # итого: 69 из 69 прошло
python main.py --extended        # проверки v81: 36/36, 159 величин
```

---

## Repository layout

```
code/
  model80/       43 physics modules (v80 heritage)
  omega4/        14 verification modules (v81 core)
  tests/         unit tests
  tools/         audit, figure and document builders
  upstream/      historical snapshots
  main.py        CLI entry point
  start.py       interactive menu
  README.md      notes on the code
  HONESTY.md     status of every quantity (axiom / definition / proven / open)
LICENSE            CC BY-NC-ND 4.0 (fallback licence text)
LICENSE-UAL-v1.0.txt   Universal Academic Licence v1.0 (main licence)
CITATION.cff       how to cite
requirements.txt   optional dependencies
```

---

## How to cite

```
Matersov, S. V. (2026). Ω⁴-UNIFIED v81: The Topological Origin of Physics
(Version v81). Zenodo. https://doi.org/10.5281/zenodo.24979019
```

Concept DOI for all versions: https://doi.org/10.5281/zenodo.23778431

## Licence

This work is distributed under the **Universal Academic Licence v1.0 (UAL-v1.0)**
(full text in `LICENSE-UAL-v1.0.txt`). If UAL-v1.0 cannot be applied for any reason,
the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International**
(CC BY-NC-ND 4.0) licence applies instead (text in `LICENSE`); in that case the
terms of CC BY-NC-ND 4.0 prevail.

Copyright (C) 2026 Sergey Viktorovich Matershov. All rights reserved.
