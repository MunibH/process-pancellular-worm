# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/nir/qc/__main__.py
# Verbatim legacy code; reads processed stages .npz + nir h5 (Dash QC app). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
import argparse, os
from nir.aggregate import load_behavior
from nir.qc import QCSession, NirVideo, launch

def main():
    """CLI: launch the NIR/confocal QC Dash app (``python -m nir.qc ...``)."""
    ap = argparse.ArgumentParser("nir.qc", description="Launch the NIR/confocal QC app")
    ap.add_argument("--proc-npz", help="processed stages (.npz with dRR0_filtered, ...)")
    ap.add_argument("--nir-h5"); ap.add_argument("--rez-h5"); ap.add_argument("--sync-h5")
    ap.add_argument("--params-json", default=None)
    ap.add_argument("--out-dir", default=os.getcwd())
    ap.add_argument("--fps", type=float, default=1.7)
    ap.add_argument("--voxel-size", type=float, nargs=3, default=[3.0, 1.0, 1.0],
                    metavar=("DZ", "DY", "DX"))
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--cmap", default="viridis")
    ap.add_argument("--nir-downsample", type=int, default=2)
    a = ap.parse_args()

    import numpy as np
    stages = {k: v for k, v in np.load(a.proc_npz).items()} if a.proc_npz else {}
    beh = load_behavior(a.rez_h5, a.sync_h5, a.params_json) if (a.rez_h5 and a.sync_h5) else None
    s = QCSession(stages, fps=a.fps, behavior=beh, out_dir=a.out_dir,
                  nir=NirVideo(a.nir_h5, downsample=a.nir_downsample) if a.nir_h5 else None,
                  voxel_size=a.voxel_size, name=os.path.basename(a.out_dir.rstrip("/")))
    s.precompute(background=False)
    launch(s, port=a.port, cmap=a.cmap, jupyter_mode=None)

if __name__ == "__main__":
    main()