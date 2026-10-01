import json
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import tqdm
import os
import sys
import pandas as pd
from skimage import measure
from scipy.spatial.distance import cdist
from scipy.ndimage import distance_transform_edt
import tifffile
from matplotlib.backends.backend_agg import FigureCanvasAgg


def _resample_spline(arr, n=64):
    """Arc-length resample an (M, 2) polyline to ``n`` (y, x) points.

    Resampling by arc length makes the frame-to-frame comparison invariant to how
    many raw points each spline has and to worm stretch/contraction, so the flip
    cost below compares body *shape*, not point counts.
    """
    arr = np.asarray(arr, dtype=float)
    if len(arr) < 2:
        return np.repeat(arr[:1], n, axis=0)
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total <= 0:
        return np.repeat(arr[:1], n, axis=0)
    t = np.linspace(0.0, total, n)
    y = np.interp(t, cum, arr[:, 0])
    x = np.interp(t, cum, arr[:, 1])
    return np.stack([y, x], axis=1)


def _resolve_orientations(sorted_vols, spline_dict, pos_constraints, n_resample=64):
    """Globally resolve per-frame flip state via dynamic programming (Viterbi).

    Each non-empty volume has two states: 0 = as-is (head = pts[0]), 1 = flipped
    (head = pts[-1]). The transition cost between consecutive frames compares the two
    splines after arc-length resampling to a common length: keeping the orientation
    costs the mean point-to-point distance with matching indexing (``d_same``), while
    flipping costs the mean distance with reversed indexing (``d_flip``). Using the
    *whole* body (not just the head) is what makes this robust: whole-worm translation
    adds equally to both terms and cancels out of the decision, and when the worm coils
    so head and tail sit close together — the case where a head-only distance is
    ambiguous and the old cost misfired — the rest of the body still disambiguates the
    orientation. Constrained positions (``pos_constraints`` = {positional_frame:
    nose_yx}) remain hard anchors: only the state whose head is nearest the annotated
    nose is allowed.

    Solving globally (rather than greedily chaining from the previous frame) means a
    single mis-flipped frame can no longer propagate its error to all later frames.

    Returns dict {positional_index: state(0/1)} for non-empty volumes.
    """
    heads = {}   # pos -> (head_as_is, head_flipped)
    resamp = {}  # pos -> (n_resample, 2) arc-length resampled spline (original order)
    order = []   # ordered positional indices of non-empty volumes
    for pos, vol in enumerate(sorted_vols):
        arr = np.asarray(spline_dict[vol])
        if arr.ndim != 2 or len(arr) == 0:
            continue
        heads[pos] = (arr[0].astype(float), arr[-1].astype(float))
        resamp[pos] = _resample_spline(arr, n_resample)
        order.append(pos)

    if not order:
        return {}

    INF = np.inf

    def unary(pos):
        """Per-state cost; a hard anchor sets the disallowed state to +inf."""
        u = [0.0, 0.0]
        if pos in pos_constraints:
            nose = np.asarray(pos_constraints[pos], dtype=float)
            d0 = np.linalg.norm(heads[pos][0] - nose)
            d1 = np.linalg.norm(heads[pos][1] - nose)
            if d0 <= d1:
                u[1] = INF
            else:
                u[0] = INF
        return u

    def transition(ppos, pos):
        """Return (d_same, d_flip): mean body distance if the two frames keep the
        same relative orientation vs. if one is reversed."""
        P = resamp[ppos]
        Q = resamp[pos]
        d_same = float(np.mean(np.linalg.norm(P - Q, axis=1)))
        d_flip = float(np.mean(np.linalg.norm(P - Q[::-1], axis=1)))
        return d_same, d_flip

    prev_cost = list(unary(order[0]))
    back = []  # back[k-1][state] = best previous state for step k
    for k in range(1, len(order)):
        pos, ppos = order[k], order[k - 1]
        u = unary(pos)
        d_same, d_flip = transition(ppos, pos)
        cur_cost = [INF, INF]
        bk = [-1, -1]
        for b in range(2):
            if u[b] == INF:
                continue
            best, best_a = INF, -1
            for a in range(2):
                if prev_cost[a] == INF:
                    continue
                # equal states preserve relative orientation (d_same); differing = flip
                c = prev_cost[a] + (d_same if a == b else d_flip)
                if c < best:
                    best, best_a = c, a
            if best_a >= 0:
                cur_cost[b] = best + u[b]
                bk[b] = best_a
        prev_cost = cur_cost
        back.append(bk)

    states = {}
    s = int(np.argmin(prev_cost))
    states[order[-1]] = s
    for k in range(len(order) - 1, 0, -1):
        s = back[k - 1][s]
        states[order[k - 1]] = s
    return states


def _log_orientation_jumps(out_dict, spline_path, margin_frac=0.15, min_abs=3.0):
    """Write oriented_flips.csv flagging frames that look mis-oriented.

    For each non-empty frame we compare its endpoints against the nearest non-empty
    neighbours on both sides. ``cost_keep`` is the head-to-head + tail-to-tail distance
    in the current (oriented) orientation; ``cost_flip`` is the same distance if this
    single frame were flipped. A frame is flagged when flipping it would markedly reduce
    the local endpoint discontinuity (``flip_gain`` = (keep - flip)/(keep + flip) beyond
    ``margin_frac`` AND an absolute improvement over ``min_abs`` px), i.e. it is a likely
    residual flip the global solve could not fix without an anchor.

    Because both endpoints are used, whole-body translation cancels, so fast *real*
    motion (a worm physically u-turning keeps its head continuous) no longer produces
    false flags the way the previous raw head-jump heuristic did. That means the
    flagged set is much closer to the frames actually worth re-annotating, so the
    annotate -> orient loop converges in one or two passes instead of many.

    A head_jump column is retained for reference / plotting.
    """
    sorted_vols = sorted(out_dict.keys())

    def endpoints(vol):
        pts = np.asarray(out_dict[vol], dtype=float)
        if pts.ndim != 2 or len(pts) == 0:
            return None
        return pts[0], pts[-1]

    nonempty = [vol for vol in sorted_vols if endpoints(vol) is not None]

    rows = []
    prev_head = None
    for vol in sorted_vols:
        ep = endpoints(vol)
        head_jump = np.nan
        if ep is not None:
            head_jump = 0.0 if prev_head is None else float(np.linalg.norm(ep[0] - prev_head))
            prev_head = ep[0]
        rows.append({'volume': vol, 'head_jump': head_jump,
                     'flip_gain': np.nan, 'flagged': False})
    row_by_vol = {r['volume']: r for r in rows}

    for idx, vol in enumerate(nonempty):
        head, tail = endpoints(vol)
        neighbours = []
        if idx > 0:
            neighbours.append(nonempty[idx - 1])
        if idx < len(nonempty) - 1:
            neighbours.append(nonempty[idx + 1])
        if not neighbours:
            continue
        cost_keep = 0.0
        cost_flip = 0.0
        for nb in neighbours:
            nh, nt = endpoints(nb)
            cost_keep += float(np.linalg.norm(head - nh) + np.linalg.norm(tail - nt))
            cost_flip += float(np.linalg.norm(tail - nh) + np.linalg.norm(head - nt))
        denom = cost_keep + cost_flip + 1e-9
        gain = (cost_keep - cost_flip) / denom  # >0 => flipping this frame would help
        row_by_vol[vol]['flip_gain'] = float(gain)
        row_by_vol[vol]['flagged'] = bool(gain > margin_frac and (cost_keep - cost_flip) > min_abs)

    if not nonempty:
        return
    df = pd.DataFrame(rows, columns=['volume', 'head_jump', 'flip_gain', 'flagged'])
    out_csv = os.path.join(spline_path, 'oriented_flips.csv')
    df.to_csv(out_csv, index=False)
    n_flag = int(df['flagged'].sum())
    print(f"Orientation: wrote {out_csv} ({n_flag} frame(s) flagged for review).")


# ---------------------------------------------------------------------------
# Spline quality checks
#
# Spline points are (y, x) and worm masks are the positional dilated.tif stack
# (dilated[pos] corresponds to sorted(out_dict)[pos]). All metrics below keep the
# (row=y, col=x) convention so residuals and distance transforms line up with the
# oriented spline coordinates.
# ---------------------------------------------------------------------------

def _worm_boundary_points(worm_binary_mask):
    """Return an (M, 2) array of (y, x) boundary points for a binary worm mask."""
    contours = measure.find_contours(worm_binary_mask.astype(float), 0.5)
    if not contours:
        return None
    return np.concatenate(contours, axis=0)


def spline_quality_metrics(spline_points, worm_boundary):
    """Calculate how well the spline follows the worm centerline.

    Args:
        spline_points: Nx2 array of spline coordinates (y, x).
        worm_boundary: Mx2 array of worm boundary points (y, x).
    """
    # Distance from each spline point to nearest boundary point.
    distances = cdist(spline_points, worm_boundary)
    min_distances = np.min(distances, axis=1)

    metrics = {
        'mean_residual': float(np.mean(min_distances)),
        'median_residual': float(np.median(min_distances)),
        'max_residual': float(np.max(min_distances)),
        'std_residual': float(np.std(min_distances)),
    }
    return metrics, min_distances


def check_spline_symmetry(spline_points, worm_binary_mask):
    """Check if spline is equidistant from worm edges via a distance transform."""
    # Distance transform: each pixel = distance to nearest boundary.
    dist_transform = distance_transform_edt(worm_binary_mask)

    # Sample distance at spline points (spline is (y, x)).
    spline_distances = []
    for point in spline_points:
        y, x = int(round(point[0])), int(round(point[1]))
        if 0 <= y < dist_transform.shape[0] and 0 <= x < dist_transform.shape[1]:
            spline_distances.append(dist_transform[y, x])

    spline_distances = np.asarray(spline_distances, dtype=float)
    if len(spline_distances) == 0:
        return {'mean_distance_to_edge': np.nan, 'std_distance_to_edge': np.nan}
    return {
        'mean_distance_to_edge': float(np.mean(spline_distances)),
        'std_distance_to_edge': float(np.std(spline_distances)),  # Low = symmetric!
    }


def visualize_spline_quality(image, spline_points, residuals, save_path=None):
    """Visualize residuals along the spline (heatmap + profile)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Residual heatmap on image (spline is (y, x) -> x=col, y=row).
    ax = axes[0]
    ax.imshow(image, cmap='gray')
    scatter = ax.scatter(spline_points[:, 1], spline_points[:, 0],
                         c=residuals, cmap='RdYlGn_r', s=30, edgecolors='black')
    plt.colorbar(scatter, ax=ax, label='Residual Distance (px)')
    ax.set_title('Spline Residuals')

    # Right: Residual profile along spline.
    ax = axes[1]
    ax.plot(residuals, linewidth=2)
    ax.axhline(np.mean(residuals), color='r', linestyle='--', label='Mean')
    ax.set_xlabel('Position along spline')
    ax.set_ylabel('Residual Distance (px)')
    ax.set_title('Residual Profile')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=120)
    plt.close(fig)


def visualize_centerline_alignment(image, spline_points, save_path=None):
    """Show distance from spline to worm edges via a distance transform."""
    binary = image > 0
    dist_transform = distance_transform_edt(binary)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Distance transform heatmap (spline is (y, x) -> x=col, y=row).
    ax = axes[0]
    im = ax.imshow(dist_transform, cmap='viridis')
    ax.plot(spline_points[:, 1], spline_points[:, 0], 'r-', linewidth=2, label='Spline')
    ax.plot(spline_points[0, 1], spline_points[0, 0], 'go', markersize=10, label='Head')
    ax.plot(spline_points[-1, 1], spline_points[-1, 0], 'r^', markersize=10, label='Tail')
    plt.colorbar(im, ax=ax, label='Distance to Edge (px)')
    ax.set_title('Distance Transform + Spline')
    ax.legend()

    # Original with overlay.
    ax = axes[1]
    ax.imshow(image, cmap='gray')
    ax.plot(spline_points[:, 1], spline_points[:, 0], 'cyan', linewidth=2)
    ax.plot(spline_points[0, 1], spline_points[0, 0], 'go', markersize=10, label='Head')
    ax.plot(spline_points[-1, 1], spline_points[-1, 0], 'r^', markersize=10, label='Tail')
    ax.set_title('Spline Overlay')
    ax.legend()

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=120)
    plt.close(fig)


def format_orientation_report(spline_points, residuals, header='SPLINE ORIENTATION QUALITY REPORT'):
    """Build a comprehensive per-frame quality report string."""
    arc = float(np.sum(np.linalg.norm(np.diff(spline_points, axis=0), axis=1)))
    lines = [
        '=' * 50,
        header,
        '=' * 50,
        f'Spline length: {len(spline_points)} points',
        f'Arc length: {arc:.1f} px',
        '',
        'Residual Statistics:',
        f'  Mean:   {np.mean(residuals):.2f} px (goal: <2px)',
        f'  Median: {np.median(residuals):.2f} px',
        f'  Std:    {np.std(residuals):.2f} px (goal: <1px for good symmetry)',
        f'  Max:    {np.max(residuals):.2f} px',
        '=' * 50,
    ]
    return '\n'.join(lines)


def run_quality_checks(out_dict, dilated, spline_path):
    """Compute per-frame spline quality metrics vs. the worm mask and save outputs.

    Writes to ``spline_path``:
      - spline_quality.csv           per-volume residual + symmetry metrics
      - spline_quality_summary.png   temporal profile of residual / symmetry
      - spline_quality_report.txt    dataset aggregate + representative frame reports
      - spline_quality_<tag>_vol<vol>.png    residual heatmap for median/worst frame
      - spline_centerline_<tag>_vol<vol>.png distance-transform overlay for same frames
    """
    sorted_vols = sorted(out_dict.keys())
    metric_cols = ['mean_residual', 'median_residual', 'max_residual', 'std_residual']
    rows = []
    cache = {}  # vol -> (spline_points, residuals, mask)

    for pos, vol in enumerate(tqdm.tqdm(sorted_vols, desc='Quality checks')):
        pts = np.asarray(out_dict[vol], dtype=float)
        base = {'volume': vol, 'n_points': 0, 'arc_length': np.nan,
                'mean_residual': np.nan, 'median_residual': np.nan,
                'max_residual': np.nan, 'std_residual': np.nan,
                'mean_distance_to_edge': np.nan, 'std_distance_to_edge': np.nan}
        if pts.ndim != 2 or len(pts) < 2 or pos >= len(dilated):
            rows.append(base)
            continue

        mask = np.asarray(dilated[pos]) > 0
        boundary = _worm_boundary_points(mask)
        residuals = None
        metrics = {c: np.nan for c in metric_cols}
        if boundary is not None:
            metrics, residuals = spline_quality_metrics(pts, boundary)
        sym = check_spline_symmetry(pts, mask)
        arc = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

        base.update({'n_points': len(pts), 'arc_length': arc, **metrics, **sym})
        rows.append(base)
        if residuals is not None:
            cache[vol] = (pts, residuals, mask)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(spline_path, 'spline_quality.csv')
    df.to_csv(csv_path, index=False)
    print(f'Quality: wrote {csv_path}')

    # Temporal summary plot.
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(df['volume'], df['mean_residual'], '-', label='mean residual')
    axes[0].fill_between(df['volume'],
                         df['mean_residual'] - df['std_residual'],
                         df['mean_residual'] + df['std_residual'],
                         alpha=0.2)
    axes[0].set_ylabel('Residual to boundary (px)')
    axes[0].set_title('Spline centerline residual per volume')
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(df['volume'], df['std_distance_to_edge'], '-', color='C1')
    axes[1].set_ylabel('Std distance-to-edge (px)\n(low = symmetric)')
    axes[1].set_xlabel('Volume')
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(spline_path, 'spline_quality_summary.png'), dpi=120)
    plt.close(fig)

    # Representative frames (median + worst by mean residual) + aggregate report.
    valid = df.dropna(subset=['mean_residual'])
    report = [
        '=' * 50,
        'SPLINE QUALITY REPORT (dataset aggregate)',
        '=' * 50,
        f'Frames analyzed: {len(valid)} / {len(df)}',
    ]
    if len(valid):
        report += [
            f'Mean arc length: {valid["arc_length"].mean():.1f} px',
            '',
            'Residual (spline -> boundary) across frames [px]:',
            f'  mean of per-frame mean:   {valid["mean_residual"].mean():.2f}',
            f'  mean of per-frame median: {valid["median_residual"].mean():.2f}',
            f'  mean of per-frame std:    {valid["std_residual"].mean():.2f}',
            f'  worst per-frame max:      {valid["max_residual"].max():.2f}',
            '',
            'Distance-to-edge symmetry across frames [px]:',
            f'  mean distance:            {valid["mean_distance_to_edge"].mean():.2f}',
            f'  mean std (low=symmetric): {valid["std_distance_to_edge"].mean():.2f}',
            '=' * 50,
        ]

        worst_vol = int(valid.loc[valid['mean_residual'].idxmax(), 'volume'])
        med_target = valid['mean_residual'].median()
        med_vol = int(valid.iloc[(valid['mean_residual'] - med_target).abs().argmin()]['volume'])
        for tag, vol in [('median', med_vol), ('worst', worst_vol)]:
            if vol not in cache:
                continue
            pts, residuals, mask = cache[vol]
            visualize_spline_quality(
                mask, pts, residuals,
                save_path=os.path.join(spline_path, f'spline_quality_{tag}_vol{vol:04d}.png'))
            visualize_centerline_alignment(
                mask, pts,
                save_path=os.path.join(spline_path, f'spline_centerline_{tag}_vol{vol:04d}.png'))
            report += ['', format_orientation_report(
                pts, residuals, header=f'{tag.upper()} FRAME (volume {vol})')]

    report_txt = '\n'.join(report)
    print(report_txt)
    with open(os.path.join(spline_path, 'spline_quality_report.txt'), 'w') as f:
        f.write(report_txt + '\n')


def orient_all(last_pt, spline_dict, constrain_frames=None, constrain_noses=None):
    """Orient every frame's spline so that it starts at the nose.

    Args:
        last_pt (array-like | None): (y, x) nose position on the first frame.
        spline_dict (dict[int, list]): volume number -> (N, 2) unoriented spline points.
        constrain_frames (list[int] | None): extra positional frame indices with known noses.
        constrain_noses (list | None): (y, x) nose positions for ``constrain_frames``.

    Returns:
        dict[int, list]: volume number -> spline points, flipped where needed and truncated
        to 350 points. Empty/invalid splines are passed through unchanged.
    """
    # spline_dict is keyed by volume number (which skips failed volumes), but the
    # nose constraints come from the nose annotator / orient_nose.csv, which index
    # label.tif by POSITIONAL frame. We build positional constraints, resolve the
    # flip state of every frame globally (see _resolve_orientations), and key the
    # output by volume number to stay consistent with the volume-named warped tifs.
    pos_constraints = {}
    # The primary nose (last_pt) anchors positional frame 0.
    if last_pt is not None:
        pos_constraints[0] = np.asarray(last_pt, dtype=float)
    if constrain_frames is not None and constrain_noses is not None:
        for frame, nose in zip(constrain_frames, constrain_noses):
            pos_constraints[int(frame)] = np.asarray(nose, dtype=float)

    sorted_vols = sorted(spline_dict.keys())
    states = _resolve_orientations(sorted_vols, spline_dict, pos_constraints)

    out_dict = {}
    for pos, vol in enumerate(sorted_vols):
        data = spline_dict[vol]
        arr = np.asarray(data)
        # no spline sometimes if tracking failed and/or segmentation failed
        if arr.ndim != 2 or len(arr) == 0:
            out_dict[vol] = data
            continue
        if states.get(pos, 0) == 1:
            data = data[::-1]
        # Truncate to a consistent body length.
        data = data[:350]
        out_dict[vol] = data
    return out_dict


def visualize_frame(seg, nodes, spline_dilation=4):
    """Return the mask with the (dilated) centerline carved out, for visual QC.

    Args:
        seg (np.ndarray): (H, W) boolean mask.
        nodes (list[tuple[int, int]]): centerline pixels.
        spline_dilation (int): radius used to thicken the centerline.

    Returns:
        np.ndarray: (H, W) boolean image.
    """
    out = np.zeros(seg.shape, np.bool)
    for node in nodes:
        out[node] = True
    # out = morphology.isotropic_dilation(out, spline_dilation)
    return np.logical_and(seg, np.logical_not(out))

def main():
    """CLI step 8 (orient): orient all splines head-first and write ``oriented.json``.

    Usage: ``python orient.py <path/to/spline.json> [nose_y nose_x write_checks [frame y x ...]]``.
    Without nose arguments, the nose (and optional constraint frames) are read from
    ``orient_nose.csv`` produced by the nose annotator. Also writes ``oriented.png`` and
    optional per-frame check images.
    """

    fullfile_spline  = sys.argv[1]
    spline_path = os.path.dirname(fullfile_spline)
    write_checks = bool(sys.argv[4]) if len(sys.argv) > 4 else True

    if len(sys.argv) >= 5:
        # nose position provided as command-line args
        last_pt = [np.clip(int(i), 0, 512) for i in sys.argv[2:4]]

        # optional constraints: remaining args are triplets of (frame, nose_y, nose_x)
        extra_args = sys.argv[5:]
        if len(extra_args) >= 3:
            constrain_frames = []
            constrain_noses = []
            for j in range(0, len(extra_args) - 2, 3):
                constrain_frames.append(int(extra_args[j]))
                constrain_noses.append([np.clip(int(extra_args[j+1]), 0, 512),
                                        np.clip(int(extra_args[j+2]), 0, 512)])
        else:
            constrain_frames = None
            constrain_noses = None
    else:
        # fall back to orient_nose.csv in the dataset directory
        csv_path = os.path.join(spline_path, 'orient_nose.csv')
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f'No nose position args provided and orient_nose.csv not found at {csv_path}')
        df = pd.read_csv(csv_path)
        nose_row = df[df['frame'] == 0].iloc[0]
        last_pt = [np.clip(int(nose_row['nose_y']), 0, 512),
                   np.clip(int(nose_row['nose_x']), 0, 512)]
        constraint_rows = df[df['frame'] != 0].sort_values('frame')
        if len(constraint_rows) > 0:
            constrain_frames = [int(r['frame']) for _, r in constraint_rows.iterrows()]
            constrain_noses = [[np.clip(int(r['nose_y']), 0, 512),
                                np.clip(int(r['nose_x']), 0, 512)]
                               for _, r in constraint_rows.iterrows()]
        else:
            constrain_frames = None
            constrain_noses = None

    #reads spline
    with open(os.path.join(spline_path,'spline.json'), 'r') as f:
        spline_dict = json.load(f)
    spline_dict = {int(k): v for k, v in spline_dict.items()}

    #orients all
    out_dict = orient_all(last_pt, spline_dict, constrain_frames, constrain_noses)

    #saves outputs
    with open(os.path.join(spline_path, 'oriented.json'), 'w') as f:
        json.dump(out_dict, f, indent=4)

    # log suspected orientation flips / large head jumps for review
    _log_orientation_jumps(out_dict, spline_path)

    #saves visual along with orientation
    dilated = tifffile.imread(os.path.join(spline_path, 'dilated.tif'))


    if write_checks: # do quality checks, and make plots
        # spline quality checks (residual to worm boundary + centerline symmetry)
        run_quality_checks(out_dict, dilated, spline_path)



        #plots oriented spline and saves visual as tif
        # visualization = np.zeros(dilated.shape, np.bool)
        plt.figure()
        plt.imshow(np.ones((512, 512)), cmap='gray', vmin=0, vmax=1)
        cmap = plt.get_cmap('viridis')
        sorted_vols = sorted(out_dict.keys())
        n_vols = len(sorted_vols)
        for pos, vol in enumerate(tqdm.tqdm(sorted_vols)):
            if len(out_dict[vol]) == 0:
                continue
            y, x = np.array(out_dict[vol]).T
            color = cmap(pos / (n_vols - 1)) if n_vols > 1 else cmap(0.0)
            plt.scatter(x[0], y[0], color=color) # plot the nose
            plt.plot(x, y, color=color)
            # dilated_frame = dilated[pos,:,:]
            # visualization[pos,:,:] = visualize_frame(dilated_frame, out_dict[vol])
        plt.tight_layout()
        plt.show()
        plt.savefig(os.path.join(spline_path, 'oriented.png'))
        # tifffile.imwrite(os.path.join(spline_path, 'oriented.tif'), visualization)

        # 1. Initialize a list to hold the rendered image arrays
        visualization_frames = []

        # 2. Get the colormap (adjust 'viridis' if a different one is needed)
        cmap = cm.get_cmap('viridis')

        # 3. Create a single figure instance outside the loop
        # We will clear and reuse this figure for each frame
        fig = plt.figure(figsize=(dilated.shape[2] / 100, dilated.shape[1] / 100), dpi=100) # Adjust figsize/dpi as needed
        canvas = FigureCanvasAgg(fig) # Use the non-interactive Agg canvas

        print("Rendering and collecting frames...")

        for pos, vol in enumerate(tqdm.tqdm(sorted_vols)):
            # Clear the figure for the new plot
            fig.clf() 
            ax = fig.add_subplot(111)

            # Plot the base image (dilated.tif is a positional stack)
            ax.imshow(dilated[pos,:,:], cmap='gray', vmin=0, vmax=1)

            # Get line and point data
            if len(out_dict[vol]) == 0:
                # If no spline data, just capture the current frame
                canvas.draw()
                s, (width, height) = canvas.print_to_buffer()
                frame_rgb = np.frombuffer(s, np.uint8).reshape((height, width, 4))[:, :, :3]
                visualization_frames.append(frame_rgb)
                continue
            y, x = np.array(out_dict[vol]).T
            color = cmap(pos / (n_vols - 1)) if n_vols > 1 else cmap(0.0) # Get the color for this frame

            # Plot the point (nose) and the line
            ax.scatter(x[0], y[0], color=color, s=50) # s is the marker size
            ax.plot(x, y, color=color, linewidth=2)
            
            # Configure the plot to remove axes, which is common for visualization stacks
            ax.set_axis_off() 
            fig.subplots_adjust(left=0, right=1, top=1, bottom=0) # Remove white margins

            # Render the figure to the canvas
            canvas.draw()
            
            # Capture the image data (RGBA format - 4 layers)
            s, (width, height) = canvas.print_to_buffer()
            
            # Convert the buffer data to a NumPy array (H, W, 4) and take only the RGB layers
            frame_rgb = np.frombuffer(s, np.uint8).reshape((height, width, 4))[:, :, :3]
            
            # Add the rendered frame to the list
            visualization_frames.append(frame_rgb)

        plt.close(fig) # Close the figure object to free up memory

        # 4. Stack and save the images
        if visualization_frames:
            # Stack all frames into a single 4D array (T, Y, X, C)
            stack_data = np.stack(visualization_frames)
            
            # Define the output path
            output_filename = os.path.join(spline_path, 'oriented_stack.tif')
            
            print(f"Saving TIFF stack to: {output_filename}")
            # Save the stack using tifffile
            # tifffile.imwrite(output_filename, stack_data, compression=1) # compress=1 is ZLIB compression
            # tifffile.imwrite(
            #     output_filename,
            #     stack_data,
            #     compression="lzma",
            # )
            tifffile.imwrite(
                output_filename,
                stack_data,
                photometric="rgb",
                compression="deflate",
                compressionargs={"level": 9},  # max deflate
            )


            print("TIFF stack saved successfully.")
        else:
            print("No frames were generated.")
