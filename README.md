# Pi Estimation Laboratory

A computational laboratory for studying *how* the mathematical constant π can be
estimated — not merely a calculator that prints its digits. The project implements
a range of estimation algorithms and compares their accuracy, convergence behavior,
and computational cost.

## Why a "laboratory"?

Different algorithms approach π in fundamentally different ways and at fundamentally
different speeds. The goal is to make those differences **visible and measurable**:
to treat each algorithm as an experiment with a known correct answer, and to study
the trade-off between accuracy and computational cost.

## Learning goals

- Computational physics (Monte Carlo methods)
- Numerical methods (series, convergence, numerical stability)
- Scientific computing in Python
- Data visualization
- Flask web development

## Status

Early development. Currently implementing the first estimation algorithm:
the Gregory–Leibniz series.

## Getting started

```bash
git clone <your-repo-url>
cd pi-estimation-laboratory

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -e .
pip install -r requirements.txt  # nothing to install yet, but this is the pattern
```