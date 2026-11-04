"""Preprocess Studio: Dash web app to inspect, annotate (encounter, bad frames), tune and re-run stage B.

    g5ht studio --nd2 /path/worm.nd2 [--port 8060]          (run on a compute node, tunnel the port)
    python -m g5ht_processing.preproc.app [--nd2 ...]
"""
from __future__ import annotations

import errno
import os
import socket


def default_port(base: int = 8050, span: int = 900) -> int:
    """Per-user default so multiple people on one node don't collide."""
    return base + (os.getuid() % span)


def port_is_free(port: int, host: str = '127.0.0.1') -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sk.bind((host, int(port)))
            return True
        except OSError as e:
            if e.errno in (errno.EADDRINUSE, errno.EACCES):
                return False
            raise


def find_free_port(start: int, host: str = '127.0.0.1', tries: int = 60) -> int:
    for p in range(int(start), int(start) + tries):
        if port_is_free(p, host):
            return p
    raise RuntimeError(f'no free port in [{start}, {start + tries})')


def launch(ds=None, port: int | None = None, tag: str = '', datasets_file=None, host: str = '0.0.0.0'):
    """Start the Studio (blocking). ``ds``: Dataset / nd2 path / OUT_DIR to preselect."""
    from .studio import serve

    if tag:
        os.environ['G5HT_TAG'] = tag
    return serve(ds, port=port, datasets_file=datasets_file, host=host)
