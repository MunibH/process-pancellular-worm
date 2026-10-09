import os
import json
import cv2
import numpy as np
import h5py
import tifffile

import utils
import nir.nir_utils as nru


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def make_rgb(frame, rmax, gmax, shape=None):
    """RGB (uint8) from a 2-channel (gfp, rfp) MIP frame."""
    gfp, rfp = frame
    if shape is None:
        shape = (gfp.shape[0], gfp.shape[1], 3)
    rgb = np.zeros(shape, np.ubyte)
    adjust = lambda f, lo, hi: np.clip((f.astype(np.float32) - lo) / (hi - lo), 0, 1)
    rgb[..., 0] = adjust(rfp, 0, rmax) * 255   # R <- RFP
    rgb[..., 1] = adjust(gfp, 0, gmax) * 255   # G <- GFP
    return rgb


def build_nir_to_confocal(confocal_to_nir, n_nir):
    """Invert list-of-arrays (confocal volume -> nir frames) -> per-NIR-frame volume idx."""
    nir_to_confocal = np.full(n_nir, -1, dtype=int)
    for conf_idx, nir_idxs in enumerate(confocal_to_nir):
        nir_idxs = np.asarray(nir_idxs)
        nir_idxs = nir_idxs[(nir_idxs >= 0) & (nir_idxs < n_nir)]
        nir_to_confocal[nir_idxs] = conf_idx
    return nir_to_confocal


def _resolve_rmax_gmax(input_name, rmax, gmax):
    """Pick per-strain defaults if not explicitly provided."""
    if rmax is not None and gmax is not None:
        return rmax, gmax
    name = input_name.lower()
    if 'isg5ht' in name:
        d_r, d_g = 850, 150
    elif 'gfp' in name:
        d_r, d_g = 1000, 400
    elif 'exg5ht' in name:
        d_r, d_g = 500, 100
    else:
        d_r, d_g = 850, 150
    return (rmax if rmax is not None else d_r,
            gmax if gmax is not None else d_g)

def _draw_spline(splines, k, ax):
    spl = splines[k]
    ax.plot(spl[:, 1], spl[:, 0], '-', color='lime', linewidth=1.5)
    ax.plot(spl[0, 1], spl[0, 0], 'bo', markersize=6)   # head or first point
    ax.plot(spl[-1, 1], spl[-1, 0], 'ro', markersize=6)  # tail or last point

# def make_nir_video_simple(
#     input_h5_pth,
#     *,
#     rez=None, # can input rez with spline field, or loads if None
#     out_fn=None,
#     out_dir=None,
#     nir_vmax=None,
#     save_fps=20,
#     nir_start=0,
#     nir_stop=None,
#     nir_step=1,
#     max_frames=None,
#     font_scale=0.8,
#     font_thick=2,
#     verbose=True,
# ):
#     """
#     Build a NIR-only video from .h5 file with frame metadata overlay.
    
#     Overlays frame number, time in seconds, and corresponding confocal volume index.
    
#     Only `input_h5_pth` is strictly required. Sync is auto-located from the output 
#     directory unless overridden.
#     """
    
#     # ---- resolve paths ----
#     if out_dir is None:
#         out_dir = utils.get_output_dir(input_h5_pth)
#     if out_fn is None:
#         out_fn = os.path.join(out_dir, 'nir', 'nir_video_simple.mp4')


#     # ---- open NIR h5 lazily ----
#     with h5py.File(input_h5_pth, 'r') as f:
#         nir_dset = f['img_nir']
#         n_nir_total, H_nir, W_nir = nir_dset.shape
        
#         # ---- select NIR frames to render ----
#         if nir_stop is None:
#             nir_stop = n_nir_total
#         nir_indices = list(range(nir_start, min(nir_stop, n_nir_total), nir_step))
#         if max_frames is not None:
#             nir_indices = nir_indices[:max_frames]
#         if not nir_indices:
#             raise ValueError("No NIR frames selected; check nir_start/stop/step.")
        
#         # ---- NIR normalization max ----
#         if nir_vmax is None:
#             sample = np.stack([nir_dset[i] for i in nir_indices[::max(1, len(nir_indices)//200)]])
#             nir_vmax = float(np.max(sample))
#         if nir_vmax <= 0:
#             nir_vmax = 1.0
        
#         # ---- output setup (isColor=True for color output) ----
#         os.makedirs(os.path.dirname(out_fn) or '.', exist_ok=True)
#         fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#         out = cv2.VideoWriter(out_fn, fourcc, save_fps, (W_nir, H_nir), isColor=False)

        
#         for count, i in enumerate(nir_indices):
#             if verbose and count % 100 == 0:
#                 print(f'Saving frame {count} / {len(nir_indices)}  (NIR idx {i})')
            
#             # ---- get frame and normalize ----
#             frame = nir_dset[i]  # lazy read
#             frame_gray = np.clip(frame.astype(np.float32) / nir_vmax * 255, 0, 255).astype(np.uint8)
            
#             out.write(frame_gray)
        
#         out.release()
    
#     if verbose:
#         print(f'Saved {len(nir_indices)} frames to: {out_fn}')
#     return out_fn

import os
from pathlib import Path
import h5py
import numpy as np
import cv2

def make_nir_video_simple(
    input_h5_pth,
    *,
    out_fn=None,
    out_dir=None,
    ext="mp4",  # "mp4" or "avi"
    nir_vmax=None,
    save_fps=20,
    nir_start=0,
    nir_stop=None,
    nir_step=1,
    max_frames=None,
    verbose=True,
):
    """
    Build a NIR-only video from an HDF5 file with optional frame metadata.

    Parameters
    ----------
    input_h5_pth : str or Path
        Path to the input .h5 file containing dataset 'img_nir'.
    out_fn : str or Path, optional
        Explicit output filename path. If provided, overrides `out_dir` and `ext`.
    out_dir : str or Path, optional
        Output directory. Defaults to utility resolving function if None.
    ext : str, default 'mp4'
        Video extension format: 'mp4' or 'avi'.
    nir_vmax : float, optional
        Maximum pixel intensity used for normalization. Auto-calculated if None.
    save_fps : int, default 20
        Frames per second for the output video.
    nir_start : int, default 0
        Start frame index.
    nir_stop : int, optional
        Stop frame index (exclusive). Defaults to total frame count.
    nir_step : int, default 1
        Step size across frames.
    max_frames : int, optional
        Maximum number of total frames to write.
    verbose : bool, default True
        Prints progress details during execution.
    """
    input_h5_pth = Path(input_h5_pth)
    ext = ext.lower().lstrip(".")

    # ---- Resolve Output Path ----
    if out_fn is None:
        if out_dir is None:
            out_dir = utils.get_output_dir(input_h5_pth)
        out_fn = Path(out_dir) / "nir" / f"nir_video_simple.{ext}"
    else:
        out_fn = Path(out_fn)

    out_fn.parent.mkdir(parents=True, exist_ok=True)

    # ---- FourCC Code Mapping ----
    codec_map = {
        "mp4": "mp4v",  # Alternatively 'avc1' or 'H264'
        "avi": "MJPG",  # Alternatively 'XVID'
    }
    fourcc_str = codec_map.get(out_fn.suffix.lstrip(".").lower(), "MJPG" if ext == "avi" else "mp4v")
    fourcc = cv2.VideoWriter_fourcc(*fourcc_str)

    # ---- Process HDF5 Dataset ----
    with h5py.File(input_h5_pth, "r") as f:
        nir_dset = f["img_nir"]
        n_nir_total, H_nir, W_nir = nir_dset.shape

        # Resolve frame index range
        stop_idx = n_nir_total if nir_stop is None else min(nir_stop, n_nir_total)
        nir_indices = np.arange(nir_start, stop_idx, nir_step)

        if max_frames is not None:
            nir_indices = nir_indices[:max_frames]

        if len(nir_indices) == 0:
            raise ValueError("No NIR frames selected; check nir_start/stop/step.")

        # Resolve normalization maximum intensity
        if nir_vmax is None:
            sample_stride = max(1, len(nir_indices) // 200)
            sample_indices = nir_indices[::sample_stride]
            sample = np.stack([nir_dset[i] for i in sample_indices])
            nir_vmax = float(np.max(sample))

        nir_vmax = max(nir_vmax, 1.0)

        # Initialize VideoWriter
        out = cv2.VideoWriter(str(out_fn), fourcc, save_fps, (W_nir, H_nir), isColor=False)

        try:
            total_frames = len(nir_indices)
            for count, idx in enumerate(nir_indices):
                if verbose and count % 100 == 0:
                    print(f"Saving frame {count}/{total_frames} (NIR idx {idx})")

                # Lazy read and 8-bit normalization
                frame = nir_dset[idx]
                frame_gray = np.clip((frame.astype(np.float32) / nir_vmax) * 255.0, 0, 255).astype(np.uint8)

                out.write(frame_gray)
        finally:
            out.release()

    if verbose:
        print(f"Successfully saved {len(nir_indices)} frames to: {out_fn}")

    return str(out_fn)

# ---------------------------------------------------------------------------
# nir + confocal concatenated video
# ---------------------------------------------------------------------------
def make_nir_video(
    input_h5_pth,
    *,
    rez=None, # can input rez with spline field, or loads if None
    out_fn=None,
    out_dir=None,
    sync=None,
    sync_h5_path=None,
    rez_h5_path=None,
    nir_vmax=None,
    save_fps=20,
    nir_start=0,
    nir_stop=None,
    nir_step=1,
    max_frames=None,
    font_scale=0.8,
    font_thick=2,
    draw_spline=False,
    verbose=True,
):
    """
    Build a NIR-only video from .h5 file with frame metadata overlay.
    
    Overlays frame number, time in seconds, and corresponding confocal volume index.
    
    Only `input_h5_pth` is strictly required. Sync is auto-located from the output 
    directory unless overridden.
    """
    
    # ---- resolve paths ----
    if out_dir is None:
        out_dir = utils.get_output_dir(input_h5_pth)
    if out_fn is None and not draw_spline:
        out_fn = os.path.join(out_dir, 'nir', 'nir_video.mp4')
    else:
        out_fn = os.path.join(out_dir, 'nir', 'nir_video_spline.mp4')
    if sync_h5_path is None:
        sync_h5_path = os.path.join(out_dir, 'nir', 'sync_results.h5')
    if rez_h5_path is None:
        rez_h5_path = os.path.join(out_dir,'nir','nir_rez.h5')
    
    # ---- load sync ----
    if sync is None:
        sync = nru.load_sync_h5(sync_h5_path)
    nir_time_sec = sync.get('nir_time_sec', None)
    nir_to_confocal = np.asarray(sync.get('nir_to_confocal', []))

    # ---- load spline ----
    if draw_spline:
        if (rez is None):
            rez = nru.load_rez_h5(rez_h5_path)
        splines = rez['splines']  # list of numpy arrays containing (x,y) spline points for each frame

    # ---- open NIR h5 lazily ----
    with h5py.File(input_h5_pth, 'r') as f:
        nir_dset = f['img_nir']
        n_nir_total, H_nir, W_nir = nir_dset.shape
        
        # ---- select NIR frames to render ----
        if nir_stop is None:
            nir_stop = n_nir_total
        nir_indices = list(range(nir_start, min(nir_stop, n_nir_total), nir_step))
        if max_frames is not None:
            nir_indices = nir_indices[:max_frames]
        if not nir_indices:
            raise ValueError("No NIR frames selected; check nir_start/stop/step.")
        
        # ---- NIR normalization max ----
        if nir_vmax is None:
            sample = np.stack([nir_dset[i] for i in nir_indices[::max(1, len(nir_indices)//200)]])
            nir_vmax = float(np.max(sample))
        if nir_vmax <= 0:
            nir_vmax = 1.0
        
        # ---- output setup (isColor=True for color output) ----
        os.makedirs(os.path.dirname(out_fn) or '.', exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_fn, fourcc, save_fps, (W_nir, H_nir), isColor=True)
        
        # Color Definitions in OpenCV BGR format
        color_spline = (0, 0, 0)   # Cyan (spline line)
        color_head   = (0, 255, 255)   # Yellow (start point)
        color_tail   = (255, 0, 255)   # Magenta (end point)
        color_border = (0, 0, 0)       # Black border for contrast
        color_text   = (255, 255, 255) # white for text
        
        for count, i in enumerate(nir_indices):
            if verbose and count % 100 == 0:
                print(f'Saving frame {count} / {len(nir_indices)}  (NIR idx {i})')
            
            # ---- get frame and normalize ----
            frame = nir_dset[i]  # lazy read
            frame_gray = np.clip(frame.astype(np.float32) / nir_vmax * 255, 0, 255).astype(np.uint8)
            
            # Convert grayscale frame to 3-channel BGR for color overlays
            frame_bgr = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
            
            # ---- draw spline ----
            if draw_spline and i < len(splines):
                pts = splines[i]
                if pts is not None and len(pts) > 0:
                    pts_xy = pts[:, [1, 0]]
                    pts_int = np.round(pts_xy).astype(np.int32).reshape((-1, 1, 2))
                    
                    # 1. Draw main spline line
                    cv2.polylines(frame_bgr, [pts_int], isClosed=False, color=color_spline, thickness=2)
                    
                    head_pt = tuple(pts_int[0, 0])
                    tail_pt = tuple(pts_int[-1, 0])
                    
                    # 2. Draw Head (Yellow dot with black outline)
                    cv2.circle(frame_bgr, head_pt, radius=6, color=color_border, thickness=-1) # Outer outline
                    cv2.circle(frame_bgr, head_pt, radius=4, color=color_head, thickness=-1)   # Inner dot
                    
                    # 3. Draw Tail (Magenta dot with black outline)
                    cv2.circle(frame_bgr, tail_pt, radius=6, color=color_border, thickness=-1) # Outer outline
                    cv2.circle(frame_bgr, tail_pt, radius=4, color=color_tail, thickness=-1)   # Inner dot

            # ---- get metadata ----
            vol = nir_to_confocal[i] if i < len(nir_to_confocal) else -1
            t = (nir_time_sec[i] if (nir_time_sec is not None and i < len(nir_time_sec))
                else np.nan)
            
            # ---- overlay text ----
            text = f'Frame: {i}  Time: {t:.2f} sec  Vol: {vol}'
            cv2.putText(frame_bgr, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color_text, font_thick)
            
            out.write(frame_bgr)
        
        out.release()
    
    if verbose:
        print(f'Saved {len(nir_indices)} frames to: {out_fn}')
    return out_fn

# ---------------------------------------------------------------------------
# nir + confocal concatenated video
# ---------------------------------------------------------------------------
def make_nir_confocal_video(
    input_h5_pth,                  # path to NIR .h5  (required)
    *,
    out_fn=None,                   # output .mp4 path; default -> OUT_DIR/nir_confocal_synced.mp4
    out_dir=None,                  # override output dir (default: utils.get_output_dir(input_h5_pth))
    tif_dir='bleach_corrected',    # which confocal MIP to use: mip_<tif_dir>.tif
    confocal_mip_path=None,        # explicit MIP tif path (overrides out_dir/tif_dir)
    sync=None,                     # preloaded sync dict; else loaded from OUT_DIR/sync_results.h5
    sync_h5_path=None,             # explicit sync h5 path
    confocal_to_nir=None,          # optional: build nir_to_confocal if not in sync
    # ---- display scaling ----
    rmax=None, gmax=None,          # confocal scaling; None -> per-strain defaults from filename
    nir_vmax=None,                 # NIR norm max; None -> global max over selected subset
    save_fps=35,
    # ---- subsetting for fast testing ----
    nir_start=0, nir_stop=None, nir_step=1,
    max_frames=None,
    # ---- appearance ----
    match='height',
    font_scale=0.8, font_thick=2,
    verbose=True,
):
    """
    Build a side-by-side NIR (left) + confocal-MIP (right) synced video directly
    from file paths, loading frames lazily.

    Only `input_h5_pth` is strictly required. Confocal MIP + sync are auto-located
    from the output directory unless overridden.
    """

    # ---- resolve paths ----
    if out_dir is None:
        out_dir = utils.get_output_dir(input_h5_pth)
    if out_fn is None:
        out_fn = os.path.join(out_dir, 'nir', 'nir_confocal_synced.mp4')
    if confocal_mip_path is None:
        confocal_mip_path = os.path.join(out_dir, f'mip_{tif_dir}.tif')
    if sync_h5_path is None:
        sync_h5_path = os.path.join(out_dir, 'nir', 'sync_results.h5')

    input_name = os.path.basename(input_h5_pth)
    rmax, gmax = _resolve_rmax_gmax(input_name, rmax, gmax)

    # ---- load sync ----
    if sync is None:
        sync = nru.load_sync_h5(sync_h5_path)
    nir_time_sec = sync.get('nir_time_sec', None)

    # ---- confocal MIP (memmap so it stays on disk) ----
    confocal_mip = tifffile.memmap(confocal_mip_path)   # (T, 2, H, W)
    # volume-number -> array-position sidecar (handles skipped volumes)
    frames_json = os.path.splitext(confocal_mip_path)[0] + '_frames.json'
    if os.path.exists(frames_json):
        with open(frames_json) as f:
            confocal_volume_numbers = json.load(f)
        vol_to_pos = {vol: pos for pos, vol in enumerate(confocal_volume_numbers)}
    else:
        vol_to_pos = None  # assume volume number == array position

    def conf_pos_from_vol(vol):
        if vol is None:
            return None
        try:
            vol = int(vol)
        except (ValueError, TypeError):
            return None
        if vol < 0:
            return None
        if vol_to_pos is not None:
            return vol_to_pos.get(vol, None)
        return vol if vol < confocal_mip.shape[0] else None

    # ---- open NIR h5 lazily ----
    with h5py.File(input_h5_pth, 'r') as f:
        nir_dset = f['img_nir']                 # (T_nir, H, W), read on demand
        n_nir_total, H_nir, W_nir = nir_dset.shape

        # nir -> confocal-volume mapping
        if 'nir_to_confocal' in sync:
            nir_to_confocal = np.asarray(sync['nir_to_confocal'])
        elif confocal_to_nir is not None:
            nir_to_confocal = build_nir_to_confocal(confocal_to_nir, n_nir_total)
        else:
            raise ValueError(
                "No nir_to_confocal in sync and no confocal_to_nir provided.")

        # ---- select NIR frames to render ----
        if nir_stop is None:
            nir_stop = n_nir_total
        nir_indices = list(range(nir_start, min(nir_stop, n_nir_total), nir_step))
        if max_frames is not None:
            nir_indices = nir_indices[:max_frames]
        if not nir_indices:
            raise ValueError("No NIR frames selected; check nir_start/stop/step.")

        # ---- NIR normalization max ----
        if nir_vmax is None:
            # sample the selected frames (reads only those slices)
            sample = np.stack([nir_dset[i] for i in nir_indices[::max(1, len(nir_indices)//200)]])
            nir_vmax = float(np.max(sample))
        if nir_vmax <= 0:
            nir_vmax = 1.0

        def nir_to_bgr(frame):
            g = np.clip(frame.astype(np.float32) / nir_vmax * 255, 0, 255).astype(np.uint8)
            return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

        # ---- output geometry ----
        H_conf, W_conf = confocal_mip.shape[2], confocal_mip.shape[3]
        H_out = H_nir
        W_conf_out = int(round(W_conf * (H_out / H_conf)))
        W_out = W_nir + W_conf_out

        os.makedirs(os.path.dirname(out_fn) or '.', exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_fn, fourcc, save_fps, (W_out, H_out), isColor=True)

        white = (255, 255, 255)
        for count, i in enumerate(nir_indices):
            if verbose and count % 100 == 0:
                print(f'Saving frame {count} / {len(nir_indices)}  (NIR idx {i})')

            # ---------- LEFT: NIR (lazy read) ----------
            nir_bgr = nir_to_bgr(nir_dset[i])       # <-- single-frame read from disk
            vol = nir_to_confocal[i] if i < len(nir_to_confocal) else -1
            t = (nir_time_sec[i] if (nir_time_sec is not None and i < len(nir_time_sec))
                 else np.nan)
            cv2.putText(nir_bgr, f'Frame: {i}  Time: {t:.2f} sec  Vol: {vol}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, font_scale, white, font_thick)

            # ---------- RIGHT: confocal MIP ----------
            pos = conf_pos_from_vol(vol)
            if pos is None:
                conf_bgr = np.zeros((H_out, W_conf_out, 3), dtype=np.uint8)
                cv2.putText(conf_bgr, 'no confocal', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, white, font_thick)
            else:
                rgb = make_rgb(confocal_mip[pos], rmax, gmax)
                conf_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                conf_bgr = cv2.resize(conf_bgr, (W_conf_out, H_out),
                                      interpolation=cv2.INTER_LINEAR)
                cv2.putText(conf_bgr, f'Vol: {vol}', (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, white, font_thick)

            out.write(np.hstack([nir_bgr, conf_bgr]))

        out.release()

    if verbose:
        print(f'Saved {len(nir_indices)} frames to: {out_fn}')
    return out_fn