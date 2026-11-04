"""Shared layer: registry, paths, style, signals, stats, events, io, Recording, prepare, plotting."""
from .registry import ALL, CONTROL, SENSOR, EXCLUDE_FIT, EXCLUDE_POOL, Worm, by_group, by_name, worm  # noqa: F401
from .paths import CACHE_ROOT, FIG_ROOT, MOVIE_ROOT, PROJECT_DIR, cache_dir, fig_dir  # noqa: F401
