#!/usr/bin/env python
"""Thin wrapper: `g5ht-analysis flow` (see g5ht_analysis/flow/run_flow.py)."""
import sys

from g5ht_analysis.flow.run_flow import main

if __name__ == "__main__":
    sys.exit(main())
