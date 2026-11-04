#!/usr/bin/env python
"""Copy the old g5ht-analysis caches / figures / movies into this project. See g5ht_analysis.import_caches."""
import sys

from g5ht_analysis.import_caches import main

if __name__ == "__main__":
    sys.exit(main())
