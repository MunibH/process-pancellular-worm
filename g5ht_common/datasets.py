"""Parsing of the ``datasets.txt`` registry and dataset directory conventions.

``datasets.txt`` is a plain-text file of ``.nd2`` paths grouped under ``# SECTION`` headers::

    # STAGE1
    /orcd/data/.../20260714/date-20260714_strain-..._worm005.nd2  (optional note)

A section runs from its header to the next line starting with ``#``. A trailing
parenthesised note on a path line is ignored.
"""
import os
import re


def read_section(datasets_path, section):
    """Return the raw paths listed under ``# <section>`` in a datasets file.

    Args:
        datasets_path (str | os.PathLike): path to the datasets.txt file.
        section (str): section name; matches any header line starting with ``# <section>``.

    Returns:
        list[str]: paths in file order, with trailing ``(notes)`` stripped. No existence
        or extension filtering is applied.
    """
    paths = []
    in_section = False
    with open(datasets_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(f"# {section}"):
                in_section = True
                continue
            if line.startswith("#"):
                if in_section:
                    break
                continue
            if in_section and line:
                paths.append(re.sub(r"\s*\(.*\)\s*$", "", line))
    return paths


def parse_datasets(datasets_path, section="UNPROCESSED"):
    """Return existing ``.nd2`` paths listed under ``# <section>``.

    Args:
        datasets_path (str | os.PathLike): path to the datasets.txt file.
        section (str): section name to read.

    Returns:
        list[str]: nd2 paths that contain ``'nd2'`` and exist on disk.
    """
    return [p for p in read_section(datasets_path, section) if "nd2" in p and os.path.exists(p)]


def dataset_dir(nd2_path):
    """Return the output directory for a recording: the nd2 path without its extension.

    Args:
        nd2_path (str): path to the ``.nd2`` recording.

    Returns:
        str: ``/.../worm001`` for ``/.../worm001.nd2`` (not created).
    """
    return os.path.splitext(nd2_path)[0]


def get_output_dir(nd2_path):
    """Create (if needed) and return the output directory named after the nd2 file.

    Args:
        nd2_path (str): path to the ``.nd2`` recording.

    Returns:
        str: the dataset output directory (see :func:`dataset_dir`).
    """
    output_dir = dataset_dir(nd2_path)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir
