"""Morphological filtering of SAM automatic masks down to one C. elegans mask per frame.

Ported from SegElegan/SAM.ipynb (pure numpy/skimage, no SAM dependency):

    raw SAM masks
      1. prune thin attachments (opening by reconstruction) + per-component shape test
      2. merge split worm pieces that touch (width-matched, union must still look like a worm)
      3. IoU non-maximum suppression, keep the single best-scoring worm
      4. fallback to the best worm-ish fragment so frames are rarely left empty
      5. subtract bubble-only SAM masks enclosed by the worm (subtract_enclosed_bubbles)

Each mask is a dict with at least {'segmentation': (H, W) bool}; SAM also supplies
'predicted_iou', which is added to the score when present.
"""
import numpy as np
from scipy.ndimage import binary_dilation
from skimage.measure import label, regionprops
from scipy.ndimage import binary_erosion
from skimage.morphology import disk, medial_axis, reconstruction

# Pixel units at the NIR camera's 732x968 frame size.
WORM_PARAMS = dict(
    min_area=20000,
    max_area=45000,
    min_width=30,
    max_width=80,
    peak_width=58,
    min_elongation=5.0,
    arc_resid_thresh=0.04,
    iou_threshold=0.5,
    max_gap_bridge_px=15,
)

def _circle_fit_residual(x, y):
    """Kasa circle fit. Returns residual/radius.

    Low value => a clean circular arc (bubble rim). Worms wiggle and give a
    larger residual.
    """
    x = x.astype(float)
    y = y.astype(float)
    if len(x) < 5:
        return 1.0
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x**2 + y**2
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, cc = sol
    r = np.sqrt(max(cc + cx**2 + cy**2, 1e-9))
    d = np.sqrt((x - cx)**2 + (y - cy)**2)
    return float(np.sqrt(np.mean((d - r)**2)) / r)


def worm_metrics(mask):
    """Pose-invariant shape metrics for a single connected component."""
    mask = mask.astype(bool)
    area = int(mask.sum())
    if area == 0:
        return None

    skel, dist = medial_axis(mask, return_distance=True)
    skel_len = int(skel.sum())
    if skel_len < 3:
        return None

    radii = dist[skel]
    mean_width = 2.0 * float(radii.mean())
    max_width  = 2.0 * float(radii.max())
    elongation = skel_len / mean_width if mean_width > 0 else 0.0

    props = regionprops(mask.astype(np.uint8))[0]
    perimeter  = props.perimeter
    circularity = (4 * np.pi * area) / (perimeter**2) if perimeter > 0 else 1.0

    ys, xs = np.nonzero(skel)
    circ_resid = _circle_fit_residual(xs, ys)

    return dict(
        area=area,
        skel_len=skel_len,
        mean_width=mean_width,
        max_width=max_width,
        elongation=elongation,
        circularity=circularity,
        solidity=props.solidity,
        eccentricity=props.eccentricity,
        circ_resid=circ_resid,
    )


def worm_score(m, params):
    """Higher score = more worm-like. Used for best-candidate fallback + NMS."""
    peak       = params['peak_width']
    width_term = np.exp(-((m['mean_width'] - peak)**2) / (2 * 10.0**2))
    arc_term   = min(m['circ_resid'] * 25.0, 1.0)
    return m['elongation'] * width_term * arc_term


def is_valid_worm_shape(mask, img_shape, params, is_fragment=False):
    """Pose-invariant test for C. elegans geometry.

    Returns (is_valid, metrics_dict).
    """
    m = worm_metrics(mask)
    if m is None:
        return False, None

    eff_min_area = params['min_area'] / 3 if is_fragment else params['min_area']
    if not (eff_min_area <= m['area'] <= params['max_area']):
        return False, m

    # Worms are thick tubes → rejects thin bubble rims / arcs.
    if not (params['min_width'] <= m['mean_width'] <= params['max_width']):
        return False, m

    # Pose-invariant elongation (relaxed for fragments so pieces can merge).
    need = params['min_elongation'] * (0.5 if is_fragment else 1.0)
    if m['elongation'] < need:
        return False, m

    # Always reject clean circular arcs, even fragments —
    # a bubble fragment should never be let through to the merge step.
    if m['circ_resid'] < params['arc_resid_thresh']:
        return False, m

    return True, m


def prune_thin_attachments(mask, min_worm_width=20):
    """Removes thin dangling attachments (bubble perimeters, menisci) from a
    thick worm body without altering the worm's original contours.
    """
    mask = mask.astype(bool)

    radius = max(3, int(min_worm_width // 2) - 2)
    selem  = disk(radius)

    # Step 1: Erode — any feature thinner than ~2*radius disappears.
    eroded = binary_erosion(mask, structure=selem, border_value=True)  # = skimage behaviour

    # If the mask was entirely thin / destroyed, return original so downstream
    # filters can handle the rejection instead.
    if not eroded.any():
        return mask

    # Step 2: Reconstruct — re-grow only the surviving thick trunk back to the
    # original SAM edges.
    reconstructed = reconstruction(eroded, mask, method='dilation').astype(bool)
    return reconstructed


def filter_worm_masks(masks, params=None):
    """Filters SAM mask dicts for C. elegans morphology, merges split worm
    segments safely, removes duplicates, and guarantees a best-candidate
    fallback so valid worms in unusual poses aren't lost.
    """
    if params is None:
        raise ValueError('params must be provided explicitly.')

    candidate_masks = []

    bridge_radius = params['max_gap_bridge_px'] // 2 + 1
    bridge_selem  = disk(bridge_radius)

    # --- Step 1: Initial Morphological Filtering ---
    for mask_dict in masks:
        seg  = mask_dict['segmentation'].astype(bool)
        H, W = seg.shape[:2]

        cleaned_seg = prune_thin_attachments(seg, min_worm_width=params['min_width'])

        labeled_seg = label(cleaned_seg.astype(np.uint8))
        for prop in regionprops(labeled_seg):
            component_mask = labeled_seg == prop.label
            ok, m = is_valid_worm_shape(
                component_mask, (H, W), params, is_fragment=True
            )
            if ok:
                candidate_masks.append({
                    'segmentation': component_mask,
                    'area':         m['area'],
                    'metrics':      m,
                    'score':        mask_dict.get('predicted_iou', 0.0) + worm_score(m, params),
                })

    if not candidate_masks:
        return []

    # --- Step 2: Merge Split Worm Segments with Width + Union Verification ---
    merged_candidates = []
    used_indices      = set()
    num_cand          = len(candidate_masks)

    for i in range(num_cand):
        if i in used_indices:
            continue

        mask_a   = candidate_masks[i]['segmentation']
        H, W     = mask_a.shape[:2]
        dilated_a = binary_dilation(mask_a, structure=bridge_selem)
        merged_mask = mask_a.copy()

        m_main = candidate_masks[i]['metrics']

        for j in range(i + 1, num_cand):
            if j in used_indices:
                continue

            mask_b = candidate_masks[j]['segmentation']

            # Proximity check.
            if not np.logical_and(dilated_a, mask_b).any():
                continue

            union_mask = np.logical_or(merged_mask, mask_b)

            # Single-component check — faster than full regionprops.
            if label(union_mask.astype(np.uint8)).max() != 1:
                continue

            m_frag = candidate_masks[j]['metrics']

            width_ratio = m_frag['mean_width'] / max(m_main['mean_width'], 1e-6)
            ok_union, m_u = is_valid_worm_shape(
                union_mask, (H, W), params, is_fragment=False
            )

            # MERGE GUARDRAILS:
            # 1. Fragment must be about as thick as the worm (rejects bubble rims).
            # 2. Fragment itself must not be a clean circular arc.
            # 3. Union must pass full worm validation (already checks max_area).
            # 4. Union must not become a clean circular arc.
            if (
                0.5 <= width_ratio <= 2.0
                and m_frag['circ_resid'] > params['arc_resid_thresh']
                and ok_union
                and m_u['circ_resid'] > params['arc_resid_thresh']
            ):
                merged_mask  = union_mask
                m_main       = m_u
                dilated_a    = binary_dilation(merged_mask, structure=bridge_selem)
                used_indices.add(j)

        used_indices.add(i)

        # Evaluate final candidate mask (single or merged).
        ok, m = is_valid_worm_shape(merged_mask, (H, W), params, is_fragment=False)
        if ok:
            merged_candidates.append({
                'segmentation': merged_mask,
                'area':         m['area'],
                'metrics':      m,
                'score':        candidate_masks[i]['score'] + worm_score(m, params),
            })

    # --- Step 3: Non-Maximum Suppression (IoU Deduplication) ---
    merged_candidates = sorted(
        merged_candidates, key=lambda x: x['score'], reverse=True
    )
    final_worm_masks = []

    for cand in merged_candidates:
        mask_a = cand['segmentation']
        keep   = True
        for kept in final_worm_masks:
            mask_b       = kept['segmentation']
            intersection = np.logical_and(mask_a, mask_b).sum()
            if intersection > 0:
                union = np.logical_or(mask_a, mask_b).sum()
                iou = intersection / union
                if iou > params['iou_threshold']:
                    keep = False
                    break
        if keep:
            final_worm_masks.append(cand)

    # Exactly one worm per frame — keep only the best-scoring mask.
    if len(final_worm_masks) > 1:
        final_worm_masks = [final_worm_masks[0]]

    # --- Step 4: Best-candidate fallback (avoid empty frames) ---
    # If strict filtering rejected everything, keep the single best-scoring
    # candidate that still has a worm-like width and minimal elongation.
    if not final_worm_masks:
        fallback = [
            c for c in candidate_masks
            if (
                params['min_width'] <= c['metrics']['mean_width'] <= params['max_width']
                and c['metrics']['elongation'] >= params['min_elongation'] * 0.6
            )
        ]
        if fallback:
            best = max(fallback, key=lambda x: worm_score(x['metrics'], params))
            final_worm_masks.append(best)

    # Clean up bookkeeping keys.
    for c in final_worm_masks:
        c.pop('score',   None)
        c.pop('metrics', None)

    return final_worm_masks


def subtract_enclosed_bubbles(worm_masks, raw_masks, params):
    """
    Post-processing: subtract bubble-like regions from the final worm mask.

    SAM often outputs a single raw mask covering both the worm and an adjacent
    bubble (they touch → same object to SAM). It *also* usually generates a
    separate smaller mask for the bubble alone.

    This function finds those bubble-only masks and subtracts them from the
    worm mask, provided they:
      1. Are substantially smaller than the worm
      2. Are mostly enclosed within the worm mask
      3. Have bubble-like shape (near-perfect circle, low elongation)

    Parameters
    ----------
    worm_masks : list[dict]   output of filter_worm_masks
    raw_masks  : list[dict]   original unfiltered SAM masks
    params     : dict         WORM_PARAMS
    """
    if not worm_masks or not raw_masks:
        return worm_masks

    for worm in worm_masks:
        worm_seg  = worm['segmentation'].astype(bool)
        worm_area = int(worm_seg.sum())

        for raw in raw_masks:
            raw_seg  = raw['segmentation'].astype(bool)
            raw_area = int(raw_seg.sum())

            if raw_area == 0:
                continue

            # 1. Bubble candidate must be substantially smaller than the worm.
            if raw_area >= worm_area * 0.4:
                continue

            # 2. ≥80% of the bubble candidate must lie inside the worm mask —
            #    rules out nearby-but-separate objects.
            overlap = int(np.logical_and(worm_seg, raw_seg).sum())
            if overlap / raw_area < 0.80:
                continue

            # 3. Compute shape metrics and apply bubble criteria.
            m = worm_metrics(raw_seg)
            if m is None:
                continue

            # Both conditions together are very specific to bubbles:
            #   circ_resid < 0.04  → nearly perfect circle (worm body: ~0.15)
            #   elongation < 5.0   → compact blob (worm body: ~10)
            is_bubble = (
                m['circ_resid'] < params['arc_resid_thresh']
                and m['elongation'] < params['min_elongation']
            )

            if is_bubble:
                worm_seg = np.logical_and(worm_seg, ~raw_seg)

        worm['segmentation'] = worm_seg

    return worm_masks


def select_worm_masks(raw_masks, params=None):
    """Steps 1-5 above. Returns a list with zero or one mask dict."""
    params = params or WORM_PARAMS
    masks = filter_worm_masks(raw_masks, params=params)
    return subtract_enclosed_bubbles(masks, raw_masks, params)
