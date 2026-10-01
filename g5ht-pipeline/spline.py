import tifffile as tif
import matplotlib.pyplot as plt
from skimage import morphology, measure
import numpy as np
import networkx as nx
import glob
import json
import tqdm
import sys
import os

r_dilation = 8
r_erosion = 32


def resolve_volume_numbers(label_path, n_frames):
    """Return the list mapping positional label-frame index -> source volume number.

    label.tif frames are a gap-free positional stack (failed volumes are absent),
    so the frame index does not equal the volume number. This recovers the true
    volume number for each frame, preferring the frames.json written during
    segmentation and falling back to the bleach_corrected/ directory ordering.
    """
    frames_json = os.path.join(label_path, 'frames.json')
    if os.path.exists(frames_json):
        with open(frames_json) as f:
            vols = json.load(f)
        if len(vols) == n_frames:
            return [int(v) for v in vols]
        print(f"Warning: frames.json has {len(vols)} entries but label has "
              f"{n_frames} frames; falling back to directory listing.")

    bleach_dir = os.path.join(label_path, 'bleach_corrected')
    if os.path.isdir(bleach_dir):
        try:
            files = sorted(
                glob.glob(os.path.join(bleach_dir, '*.tif')),
                key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
            )
            vols = [int(os.path.splitext(os.path.basename(p))[0]) for p in files]
        except ValueError:
            vols = []
        if len(vols) == n_frames:
            return vols

    print("Warning: could not map label frames to volume numbers; using positional "
          "indices. Downstream warp/registration may be misaligned if any volumes "
          "were skipped.")
    return list(range(n_frames))


def load_and_plot_spline_overlay(pth, save=False):
    """Plot the first frame's spline over its segmentation label.

    Args:
        pth (str): dataset output directory containing ``label.tif`` and ``spline.json``.
        save (bool): if True, also write ``spline_0000.png`` to ``pth``.
    """
    # pth: main output folder path containing label.tif and spline.json
    label = tif.imread(os.path.join(pth, 'label.tif'))[0,:,:] # first frame (H,W)
    # load spline.json
    spline_json = os.path.join(pth, 'spline.json')
    with open(spline_json, 'r') as f:
        spline_data = json.load(f)

    # spline.json is keyed by volume number, which may not include '0' if the first
    # volume failed; use the smallest key, which corresponds to label frame 0.
    first_key = min(spline_data.keys(), key=int)
    spline0 = np.array(spline_data[first_key]) # (points,2) array of (y,x) spline coords for first frame

    plot_spline_overlay(label, spline0, pth, save=save)


def plot_spline_overlay(label, spline, save_pth, save=True):
    """Plot a centerline over a label image, marking the first (green) and last (red) points.

    Args:
        label (np.ndarray): (H, W) label/segmentation image.
        spline (np.ndarray): (N, 2) array of (y, x) spline points.
        save_pth (str): directory to save ``spline_0000.png`` into.
        save (bool): whether to save the figure.
    """
    # label: single frame label (H,W)
    # spline: numpy array of (P,2) coordinates of spline points (y,x)
    # load spline.json

    # plot label and spline for first frame, make the title the (y,x) coords of the first and last points of the spline
    plt.figure(figsize=(8,8))
    plt.imshow(label, cmap='gray')
    plt.plot(spline[:,1], spline[:,0], '-', linewidth=3)
    plt.plot(spline[0,1], spline[0,0], 'go', markersize=10) # first point
    plt.plot(spline[-1,1], spline[-1,0], 'ro', markersize=10) # last point
    plt.title(f'First Point (green): ({spline[0,0]}, {spline[0,1]}), Last Point (red): ({spline[-1,0]}, {spline[-1,1]})')
    # make the x and y ticks more dense
    plt.xticks(np.arange(0, label.shape[1], 25))
    plt.yticks(np.arange(0, label.shape[0], 25))
    # axis equal
    plt.axis('equal')
    if save:
        plt.savefig(os.path.join(save_pth, 'spline_0000.png'), dpi=300)
    plt.show()


def get_dilated_seg(seg, r=r_dilation):
    """Keep the largest connected component of a segmentation and dilate it.

    Args:
        seg (np.ndarray): (H, W) boolean segmentation.
        r (int): isotropic dilation radius in pixels.

    Returns:
        np.ndarray: (H, W) boolean mask (all False if ``seg`` is empty).
    """
    label_img = measure.label(seg)
    props = measure.regionprops(label_img)
    if len(props) == 0:
        return np.zeros(seg.shape, np.bool)
    main_label = max(props, key=lambda p: p.area).label
    seg = (label_img == main_label)
    seg = morphology.isotropic_dilation(seg, r)
    return seg

def get_ske(seg, r=(r_erosion + r_dilation)):
    """Erode a mask and skeletonize it.

    Args:
        seg (np.ndarray): (H, W) boolean mask.
        r (int): isotropic erosion radius applied before skeletonization.

    Returns:
        np.ndarray: (H, W) boolean skeleton.
    """
    seg = morphology.isotropic_erosion(seg.copy(), r)
    ske = morphology.skeletonize(seg)
    return ske

def make_graph(ske):
    """Convert a skeleton image into an 8-connected pixel graph.

    Args:
        ske (np.ndarray): (H, W) boolean skeleton.

    Returns:
        networkx.Graph: nodes are (row, col) tuples, edges join neighbouring skeleton pixels.
    """
    G = nx.Graph()
    rows, cols = [i.tolist() for i in np.where(ske)]
    for r, c in zip(rows, cols):
        G.add_node((r, c))
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            neighbor = (r + dr, c + dc)
            if 0 <= neighbor[0] < ske.shape[0] and 0 <= neighbor[1] < ske.shape[1]:
                if ske[neighbor]:
                    G.add_edge((r, c), neighbor)
    return G

def get_largest(G):
    """Remove branch points (degree > 2) and return the largest remaining path.

    Args:
        G (networkx.Graph): skeleton graph from :func:`make_graph` (modified in place).

    Returns:
        networkx.Graph: subgraph view of the largest connected component (may be empty).
    """
    nodes_to_remove = [node for node, degree in G.degree() if degree > 2]
    G.remove_nodes_from(nodes_to_remove)
    try:
        largest_subgraph = max(nx.connected_components(G), key=len)
    except ValueError: #max()np.iterablee argument is empty
        largest_subgraph = []
    return G.subgraph(largest_subgraph)

def follow_nodes(G):
    """Order the nodes of a simple path by walking from one endpoint.

    Args:
        G (networkx.Graph): path graph with at least one degree-1 node.

    Returns:
        list[tuple[int, int]]: (row, col) nodes in path order.
    """
    start_node = next(node for node, degree in G.degree() if degree == 1)
    nodes_in_order = list(nx.bfs_edges(G, source=start_node))
    ordered_nodes = [start_node] + [v for u, v in nodes_in_order]
    return ordered_nodes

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
    out = morphology.isotropic_dilation(out, spline_dilation)
    return np.logical_and(seg, np.logical_not(out))

def main():
    """CLI step 7 (spline): fit a centerline to every frame of ``label.tif``.

    Usage: ``python spline.py <path/to/label.tif>``. Writes ``dilated.tif``, ``spline.tif``,
    ``spline.json`` (volume number -> list of (y, x) points) and ``spline_0000.png`` next to
    the label file.
    """

    fullfile_label  = sys.argv[1]
    label_path = os.path.dirname(fullfile_label)

    #reads label
    label = tif.imread(fullfile_label)
    # label = label[484:,:,:]

    # map each positional label frame back to its source volume number so that
    # spline.json is keyed by volume number (the identifier used by the volume-named
    # bleach_corrected/warped/masks tifs) rather than by gap-free positional index.
    volume_numbers = resolve_volume_numbers(label_path, len(label))

    #initializes outputs
    dilated_label = np.zeros(label.shape, np.bool)
    visualization = np.zeros(label.shape, np.bool)
    spline_dict = {}

    #iterates through frames
    for i, frame in tqdm.tqdm(enumerate(label), total=len(label)):
        dilated_seg = get_dilated_seg(frame)
        ske = get_ske(dilated_seg)
        largest = get_largest(make_graph(ske))
        if len(largest) == 0:
            nodes = []
        else:
            try:
                nodes = follow_nodes(largest)
            except Exception as e:
                print(f"Error processing frame {i}: {e}")
                print('Setting nodes to empty list for this frame.')
                nodes = []  

        #writes to outputs
        dilated_label[i] = dilated_seg
        visualization[i] = visualize_frame(dilated_seg, nodes)
        spline_dict[volume_numbers[i]] = nodes

    #saves outputs
    tif.imwrite(os.path.join(label_path, 'dilated.tif'), dilated_label)
    tif.imwrite(os.path.join(label_path, 'spline.tif'), visualization)
    with open(os.path.join(label_path, 'spline.json'), 'w') as f:
        json.dump(spline_dict, f, indent=4)
        
    # save first frame overlay to assist with orientation
    plot_spline_overlay(label[0,:,:], np.array(spline_dict[volume_numbers[0]]), label_path, save=True)
