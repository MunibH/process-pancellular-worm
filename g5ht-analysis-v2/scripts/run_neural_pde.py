#!/usr/bin/env python
"""Thin wrapper: `g5ht-analysis neural-pde` (see g5ht_analysis/pde/run_neural_pde.py)."""
import sys

from g5ht_analysis.pde.run_neural_pde import main

if __name__ == "__main__":
    sys.exit(main())
