#!/usr/bin/env python
"""Thin wrapper: ``g5ht-analysis dimred`` (see g5ht_analysis/dimred/run_dimred.py)."""
import sys

from g5ht_analysis.dimred.run_dimred import main

if __name__ == '__main__':
    sys.exit(main())
