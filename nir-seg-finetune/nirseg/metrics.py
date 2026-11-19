"""Per-frame segmentation metrics, including ones that reflect what the pipeline does next.

g5ht-pipeline/nir/nir_segment.py turns a thresholded mask into a worm by
`clean_mask` (drop specks/holes, keep the largest connected component, fill holes) and
then skeletonizes it into the centerline that every posture/locomotion feature uses.
Pixel Dice alone hides the failures that matter there (a stray blob that wins the
largest-component vote, a worm split in two, a truncated tail), so each frame also gets
metrics after clean_mask and on the skeleton.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology

_EPS = 1e-9


def dice(a, b):
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else np.logical_and(a, b).sum() / u


def clean_mask(mask, min_size=100):
    """Same steps as g5ht-pipeline nir_segment.clean_mask."""
    m = morphology.remove_small_objects(mask.astype(bool), max_size=min_size)
    m = morphology.remove_small_holes(m, max_size=min_size)
    lab = measure.label(m, connectivity=2)
    if lab.max() == 0:
        return np.zeros_like(m, dtype=bool)
    counts = np.bincount(lab.ravel()); counts[0] = 0
    return ndi.binary_fill_holes(lab == counts.argmax())


def n_components(mask, min_size=100):
    m = morphology.remove_small_objects(mask.astype(bool), max_size=min_size)
    return int(measure.label(m, connectivity=2).max())


def _boundary(m):
    return m & ~ndi.binary_erosion(m, structure=np.ones((3, 3), bool), border_value=0)


def boundary_distances(a, b):
    """Distances from each boundary pixel of a to b's boundary, and vice versa."""
    ba, bb = _boundary(a.astype(bool)), _boundary(b.astype(bool))
    if not ba.any() or not bb.any():
        return None, None
    da = ndi.distance_transform_edt(~bb)[ba]
    db = ndi.distance_transform_edt(~ba)[bb]
    return da, db


def boundary_f1(a, b, tol=2.0):
    """Fraction of boundary pixels within `tol` px of the other boundary (F1 of the two)."""
    da, db = boundary_distances(a, b)
    if da is None:
        return float(a.any() == b.any())
    p, r = (da <= tol).mean(), (db <= tol).mean()
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def hd95(a, b):
    da, db = boundary_distances(a, b)
    return np.nan if da is None else float(np.percentile(np.r_[da, db], 95))


def skeleton(mask):
    return morphology.skeletonize(mask.astype(bool)) if mask.any() else np.zeros_like(mask, bool)


def centerline_distance(sk_pred, sk_gt):
    """Symmetric mean distance (px) between two skeletons."""
    if not sk_pred.any() or not sk_gt.any():
        return np.nan
    d1 = ndi.distance_transform_edt(~sk_gt)[sk_pred].mean()
    d2 = ndi.distance_transform_edt(~sk_pred)[sk_gt].mean()
    return float((d1 + d2) / 2)


def frame_metrics(pred, gt, bf_tol=2.0):
    """All metrics for one binary prediction vs one binary ground-truth mask."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    pc, gc = clean_mask(pred), clean_mask(gt)
    sp, sg = skeleton(pc), skeleton(gc)
    gt_area = max(int(gt.sum()), 1)
    gt_skel = int(sg.sum())
    return {
        "dice": dice(pred, gt),
        "iou": iou(pred, gt),
        "boundary_f1": boundary_f1(pred, gt, bf_tol),
        "hd95_px": hd95(pred, gt),
        "dice_clean": dice(pc, gc),          # after the pipeline's largest-component cleanup
        "gt_recall_clean": np.logical_and(pc, gc).sum() / max(int(gc.sum()), 1),
        "n_components": n_components(pred),
        "area_ratio": pred.sum() / gt_area,
        "skel_len_rel_err": (int(sp.sum()) - gt_skel) / gt_skel if gt_skel else np.nan,
        "centerline_dist_px": centerline_distance(sp, sg),
        "empty_pred": bool(not pred.any()),
        "gt_fg_frac": gt.mean(),
    }


def dice_vs_threshold(prob, gt, thresholds):
    """Dice of (prob > t) vs gt for each threshold t."""
    gt = gt.astype(bool)
    g = gt.sum()
    out = []
    for t in thresholds:
        p = prob > t
        s = p.sum() + g
        out.append(1.0 if s == 0 else 2.0 * np.logical_and(p, gt).sum() / s)
    return np.asarray(out)


# Frame-level failure definition used in summaries; tuned to "the centerline will be wrong".
def is_failure(m, dice_clean_min=0.8, skel_err_max=0.25):
    bad_skel = np.isfinite(m["skel_len_rel_err"]) and abs(m["skel_len_rel_err"]) > skel_err_max
    return bool(m["empty_pred"] or m["dice_clean"] < dice_clean_min or bad_skel)
