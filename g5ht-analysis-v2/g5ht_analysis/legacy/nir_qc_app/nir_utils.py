# ARCHIVED 2026-11-02 from /orcd/home/002/munib/code/g5ht/g5ht-analysis/nir/nir_utils.py
# Verbatim legacy code; reads nir_rez.h5 (format 1; velocity sign bug, see g5ht-processing GUIDE Appendix A). Not imported by current g5ht_analysis code.
# See g5ht_analysis/legacy/README.md for the catalogue and successors.
import json

import h5py
import numpy as np
import pickle
from typing import Optional

import numpy as np
import pandas as pd

from nir.params import Params

def downsample_idx(m, maxp=3000):
    return np.arange(m) if m <= maxp else np.linspace(0, m - 4, maxp).astype(int)

def print_h5_structure(h5_path):
    """Recursively print all datasets and groups in an HDF5 file."""
    def visitor(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f"  {name:40s} shape={str(obj.shape):20s} dtype={obj.dtype}")
        elif isinstance(obj, h5py.Group):
            print(f"  {name}/  (group)")

    with h5py.File(h5_path, 'r') as f:
        print(f"\nHDF5 file structure: {h5_path}\n")
        f.visititems(visitor)
        
        # Key checks
        print("\n--- Key Dataset Info ---")
        if 'img_nir' in f:
            shape = f['img_nir'].shape
            print(f"  img_nir: {shape}  (n_frames={shape[0] if len(shape)==3 else shape[2]})")
        else:
            print("  ⚠ img_nir NOT FOUND")
            
        if 'daqmx_ai' in f:
            print(f"  daqmx_ai: {f['daqmx_ai'].shape}")
        else:
            print("  ⚠ daqmx_ai NOT FOUND")
            
        if 'daqmx_di' in f:
            print(f"  daqmx_di: {f['daqmx_di'].shape}")
        else:
            print("  ⚠ daqmx_di NOT FOUND")
            
        if 'img_metadata' in f:
            for key in f['img_metadata'].keys():
                print(f"  img_metadata/{key}: {f['img_metadata'][key].shape}")
        else:
            print("  ⚠ img_metadata NOT FOUND")
            
            
def load_img_nir(h5_path, frames=None):
    """Load a specific frame of img_nir from the HDF5 file.
    
    Args:
        h5_path (str): Path to the HDF5 file.
        frames (int or list of int, optional): Frame index or indices to load. If set to None, loads all frames.

    Returns:
        np.ndarray: The requested frame(s) of img_nir.

    Raises:
        KeyError: If the img_nir dataset is not found in the HDF5 file.

    """
    with h5py.File(h5_path, 'r') as f:
        if 'img_nir' in f:
            if frames is None:
                img_nir = f['img_nir'][:]
            elif isinstance(frames, int):
                img_nir = f['img_nir'][frames]
            elif isinstance(frames, (list, tuple, np.ndarray)):
                idx = np.asarray(frames, dtype=int)
                order = np.argsort(idx)                  # h5py needs increasing indices
                uniq, inv = np.unique(idx[order], return_inverse=True)
                block = f['img_nir'][uniq.tolist()]
                out = np.empty((idx.size,) + block.shape[1:], dtype=block.dtype)
                out[order] = block[inv]
                img_nir = out
            else:
                raise ValueError("frames must be an int, list of int, or None")
            return img_nir
        else:
            raise KeyError("img_nir dataset not found in HDF5 file.")
        
def feat_to_stage(feat, pos_stage, center_frame_px, px_to_mm):
    """Convert DLC feature pixel coordinates to stage coordinates (mm).

    Parameters
    ----------
    feat : array of shape (n_frames, 3, 2), DLC features in pixels.
           [:,0,:] = nose, [:,1,:] = metacorpus, [:,2,:] = grinder
    pos_stage : array of shape (n_frames, 2), stage position in mm.
    center_frame_px : array of shape (2,), frame center [x, y] in pixels.
    px_to_mm : float, conversion factor from pixels to mm.

    Returns
    -------
    stage_coords : array of shape (n_frames, 3, 2), stage coordinates in mm.
    """
    # Offset of each feature from frame center, in pixels
    # center_frame_px broadcast: (2,) -> (1, 1, 2)
    offset_px = feat - center_frame_px[np.newaxis, np.newaxis, :]  # (n_frames, 3, 2)

    # Convert offset to mm
    offset_mm = offset_px * px_to_mm                               # (n_frames, 3, 2)

    # Add stage position: (n_frames, 2) -> (n_frames, 1, 2) to broadcast across features
    stage_coords = pos_stage[:, np.newaxis, :] + offset_mm         # (n_frames, 3, 2)

    return stage_coords

# ═══════════════════════════════════════════════════════════════════════════
#  Loading the NIR result bundle ('rez') written by nir_pipeline.save_rez_h5
# ═══════════════════════════════════════════════════════════════════════════
#
# Symmetric counterpart to nir.nir_pipeline.save_rez_h5. Reconstructs the same
# dict, including:
#   - the None-padded per-frame lists (splines, angles, widths, normals,
#     perp_endpoints, intensity_profiles), rebuilt from valid_mask;
#   - the variable-length skeletons list;
#   - a fitted sklearn PCA object (so pca.transform still works);
#   - the nested locomotion / posture / confocal metric dicts.
# See the layout comment in nir_pipeline.py for the on-disk structure.

# per-frame fields whose None-pattern is exactly ~valid_mask (see nir_segment)
_REZ_PER_FRAME_FIELDS = ("splines", "angles", "widths", "normals",
                         "perp_endpoints", "intensity_profiles")


def _unstack_optional(arr, valid):
    """Inverse of nir_pipeline._stack_optional: (N, ...) array + validity mask
    -> list of per-frame arrays with None where invalid."""
    return [arr[i] if valid[i] else None for i in range(len(arr))]


def _read_group(group):
    """Recursively read an HDF5 group into a (possibly nested) dict.

    Attributes -> scalars/strings; datasets -> numpy arrays; subgroups -> dicts.
    """
    d = {}
    for k, v in group.attrs.items():
        d[k] = v
    for k in group:
        item = group[k]
        if isinstance(item, h5py.Group):
            d[k] = _read_group(item)
        else:
            d[k] = item[:]
    return d


def _reconstruct_pca(group):
    """Rebuild a fitted sklearn PCA object from its stored parameters."""
    from sklearn.decomposition import PCA
    n_comp = int(group.attrs["n_components"])
    pca = PCA(n_components=n_comp)
    pca.components_ = group["components_"][:]
    pca.mean_ = group["mean_"][:]
    pca.explained_variance_ = group["explained_variance_"][:]
    pca.explained_variance_ratio_ = group["explained_variance_ratio_"][:]
    pca.n_components_ = n_comp
    return pca


def load_sync_h5(path: str) -> dict:
    """Load sync results from an HDF5 file saved by ``save_sync_h5``.

    Returns a dict with the same keys as the pickle version.
    ``confocal_to_nir`` is reconstructed as a list of numpy arrays.
    """
    with h5py.File(path, 'r') as f:
        confocal_to_nir = [f['confocal_to_nir'][i] for i in range(f['confocal_to_nir'].shape[0])]
        data = {
            'confocal_to_nir': confocal_to_nir,
            'nir_to_confocal': f['nir_to_confocal'][:],
            'timing_stack': f['timing_stack'][:],
            'timing_nir': f['timing_nir'][:],
            'timing_piezo': f['timing_piezo'][:],
            'nir_time_sec': f['nir_time_sec'][:],
            'piezo_to_confocal': f['piezo_to_confocal'][:],
        }
    return data


def load_sync_pkl(path: str) -> dict:
    """Load sync results from a pickle file."""
    with open(path, 'rb') as f:
        return pickle.load(f)

def load_rez_h5(path, load_seg=False, load_skeleton=False, load_per_frame=True):
    """Load the NIR result bundle saved by `nir.nir_pipeline.save_rez_h5`.

    Parameters
    ----------
    path : str, path to the ``nir_rez.h5`` file.

    Returns
    -------
    rez : dict with the same structure as returned by
          `nir.nir_pipeline.analyze_dataset`:
            'seg'                : (N,H,W) uint8
            'skeletons'          : list of (M,2) arrays or None
            'splines','angles','widths','normals','perp_endpoints',
            'intensity_profiles' : lists of arrays or None (per frame)
            'areas'              : (N,) float
            'valid_mask'         : (N,) bool
            'angle_matrix','pca_scores','eigenworms','explained_var'
            'pca'                : fitted sklearn PCA (or absent)
            'frame_indices'      : list of int
            'flipped','orient_score','intensity_template'  (orientation)
            'pos_stage_mm','pos_feature'                    (raw)
            'locomotion','posture','confocal'               (metric dicts)
    """
    rez = {}
    with h5py.File(path, "r") as f:
        valid = f["valid_mask"][:]
        rez["valid_mask"] = valid
        rez["areas"] = f["areas"][:]
        rez["frame_indices"] = f["frame_indices"][:].tolist()
        if load_seg:
            rez["seg"] = f["seg"][:]

        # --- fixed-length per-frame fields (rebuild None via valid_mask) ---
        # (the bulk of the file; skip with load_per_frame=False when only metrics are needed)
        n = len(valid)
        pf = (f["per_frame"] if "per_frame" in f else {}) if load_per_frame else {}
        for key in _REZ_PER_FRAME_FIELDS:
            if key in pf:
                rez[key] = _unstack_optional(pf[key][:], valid)
            else:
                rez[key] = [None] * n

        # --- variable-length skeletons ------------------------------------
        if load_skeleton:
            sk = f["skeletons"]
            present = sk["present"][:]
            rez["skeletons"] = [sk[str(i)][:] if present[i] else None
                                for i in range(len(present))]

        # --- flat arrays ---------------------------------------------------
        for key in ("angle_matrix", "pca_scores", "eigenworms", "explained_var",
                    "flipped", "orient_score", "intensity_template",
                    "pos_stage_mm", "pos_feature"):
            if key in f:
                rez[key] = f[key][:]

        # --- PCA object ----------------------------------------------------
        if "pca" in f:
            rez["pca"] = _reconstruct_pca(f["pca"])

        # --- metric dicts --------------------------------------------------
        for key in ("locomotion", "posture", "confocal"):
            if key in f:
                rez[key] = _read_group(f[key])

    return rez

def load_nir_params(path: str) -> dict:
    """Load NIR processing parameters from a JSON file saved by `save_params`.

    Parameters
    ----------
    path : str, path to the JSON file.

    Returns
    -------
    params : dict of parameter names and values.
    """
    return Params(**json.load(open(path, 'r')))


def h5_shape(h5_path, key='img_nir'):
    """Shape/dtype of a dataset without reading it."""
    with h5py.File(h5_path, 'r') as f:
        d = f[key]
        return tuple(d.shape), d.dtype


def save_encounter(path, payload: dict):
    """Write the food-encounter label (see qc.session.Encounter)."""
    import os
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        json.dump(payload, f, indent=2)
    return path


def load_encounter(path) -> Optional[dict]:
    """Read encounter.json written by the QC app; None if absent."""
    import os
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def compute_pumping_rate(
    pumps_sec,
    method="instantaneous",
    window_size=1.0,
    bin_size=1.0,
    unit="bpm",
):
    """Converts C. elegans pumping onset times (in seconds) to pumping rates.

    Parameters
    ----------
    pumps_sec : array-like
        Array or Series of pump onset times in seconds (must be sorted).
    method : str, optional
        - 'instantaneous': Calculates rate based on inter-pump intervals (IPIs).
        - 'rolling': Rolling window rate centered or trailing each pump.
        - 'binned': Resamples rates into fixed time bins across the recording duration.
    window_size : float, optional
        Window size in seconds for 'rolling' method. Default is 1.0.
    bin_size : float, optional
        Bin width in seconds for 'binned' method. Default is 1.0.
    unit : str, optional
        - 'bpm': Pumps per minute (default, standard for C. elegans).
        - 'hz': Pumps per second (Hertz).

    Returns
    -------
    pandas.DataFrame
        DataFrame containing timestamps and calculated rates.


    Examples
    --------
    # # Option 1: Get Instantaneous Rate (Inter-Pump Interval method)
    # rate_df = nru.compute_pumping_rate(pumps_sec, method="instantaneous", unit="bpm")

    # # Option 3: Get Binned Rate (e.g., average rate every 1 second)
    # binned_df = nru.compute_pumping_rate(
    #     pumps_sec, method="binned", bin_size=1.0, unit="bpm"
    # )

    # # Option 2: Get Rolling Rate using a 2-second moving window
    rolling_df = nru.compute_pumping_rate(
        pumps_sec, method="rolling", window_size=2.0, unit="bpm"
)

    """
    pumps = np.sort(np.asarray(pumps_sec))
    scale = 60.0 if unit.lower() == "bpm" else 1.0

    if method == "instantaneous":
        # Calculate Inter-Pump Interval (IPI)
        ipis = np.diff(pumps)

        # Avoid division by zero for simultaneous detections
        ipis = np.where(ipis == 0, np.nan, ipis)

        # Instantaneous rate between pump N and N+1
        rates = (1.0 / ipis) * scale

        # Return aligned with the onset times (last pump has NaN rate)
        return pd.DataFrame(
            {
                "time_sec": pumps,
                "ipi_sec": np.append(ipis, np.nan),
                f"rate_{unit}": np.append(rates, np.nan),
            }
        )

    elif method == "rolling":
        # Calculate rate around each pump using a moving time window
        rates = []
        half_w = window_size / 2.0

        for t in pumps:
            # Count pumps within the window [t - half_w, t + half_w]
            count = np.sum((pumps >= (t - half_w)) & (pumps <= (t + half_w)))
            rate = (count / window_size) * scale
            rates.append(rate)

        return pd.DataFrame({"time_sec": pumps, f"rate_{unit}": rates})

    elif method == "binned":
        # Calculate rate in fixed time steps from t=0 to total duration
        if len(pumps) == 0:
            return pd.DataFrame(columns=["time_sec", f"rate_{unit}"])

        max_time = pumps[-1]
        bins = np.arange(0, max_time + bin_size, bin_size)
        counts, bin_edges = np.histogram(pumps, bins=bins)

        bin_centers = bin_edges[:-1] + (bin_size / 2.0)
        rates = (counts / bin_size) * scale

        return pd.DataFrame({"time_sec": bin_centers, f"rate_{unit}": rates})

    else:
        raise ValueError(
            "Invalid method. Choose 'instantaneous', 'rolling', or 'binned'."
        )