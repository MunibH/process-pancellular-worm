#!/usr/bin/env python
"""Wrapper: ``g5ht-analysis spatiotemporal`` (see g5ht_analysis/spatial/run_spatiotemporal.py)."""
import sys

from g5ht_analysis.spatial.run_spatiotemporal import main

if __name__ == "__main__":
    sys.exit(main())
