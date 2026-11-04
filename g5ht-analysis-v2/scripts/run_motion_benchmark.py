#!/usr/bin/env python
"""Thin wrapper: ``g5ht-analysis motion-benchmark`` (see g5ht_analysis/artifacts/run_benchmark.py)."""
import sys

from g5ht_analysis.artifacts.run_benchmark import main

if __name__ == '__main__':
    sys.exit(main())
