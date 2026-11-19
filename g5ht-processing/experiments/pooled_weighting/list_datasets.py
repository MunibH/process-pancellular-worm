"""Print the .nd2 paths of a datasets.txt section that have a preprocessed output (one per line)."""
import os
import sys

from g5ht_processing.common.datasets import parse_datasets
from g5ht_processing.common.paths import DATASETS_TXT
from g5ht_processing.preproc import io

for nd2 in parse_datasets(str(DATASETS_TXT), sys.argv[1] if len(sys.argv) > 1 else 'PREPROCESS'):
    if os.path.exists(io.output_path(io.out_dir_from(nd2))):
        print(nd2)
