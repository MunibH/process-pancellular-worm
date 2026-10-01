
'''
same as spline.py except that it extrapolates the spline to the edge of the image if the spline ends are near the edge, which is useful for worms that are partially out of frame
this works well, but there's too many edges cases too handle. not using this for now, but keeping it around in case we want to revisit it later
'''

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



def extrapolate_boundary_spline(nodes, image_shape, margin=45, fit_length=30):
    """
    Detects kinks near the boundary, removes them, and extrapolates 
    a tangent line based on the true trajectory of the worm to the edge.
    """
    if not nodes or len(nodes) < margin * 2:
        return nodes
        
    nodes = np.array(nodes)
    max_y, max_x = image_shape
    
    def in_margin(y, x):
        return y < margin or y > max_y - margin or x < margin or x > max_x - margin

    # --- 1. Fix the START of the spline ---
    if in_margin(nodes[0, 0], nodes[0, 1]):
        # Find the first valid node safely outside the kink margin
        valid_idx = next((i for i, (y, x) in enumerate(nodes) if not in_margin(y, x)), 0)
        
        if valid_idx > 0 and valid_idx + fit_length < len(nodes):
            p_edge = nodes[valid_idx]
            p_inner = nodes[valid_idx + fit_length]
            
            # Calculate vector pointing OUTWARD toward the boundary
            dy = p_edge[0] - p_inner[0]
            dx = p_edge[1] - p_inner[1]
            length = np.hypot(dy, dx)
            
            if length > 0:
                dy, dx = dy / length, dx / length
                new_pts = []
                cy, cx = p_edge[0], p_edge[1]
                
                # Step outward pixel-by-pixel until hitting the true image boundary
                while 0 <= cy < max_y and 0 <= cx < max_x:
                    new_pts.append((int(cy), int(cx)))
                    cy += dy
                    cx += dx
                    
                # Reverse new_pts so it flows correctly into the main body array
                nodes = np.vstack((new_pts[::-1], nodes[valid_idx+1:]))

    # --- 2. Fix the END of the spline ---
    if in_margin(nodes[-1, 0], nodes[-1, 1]):
        # Find the last valid node safely outside the kink margin
        valid_idx = next((i for i in range(len(nodes)-1, -1, -1) if not in_margin(nodes[i, 0], nodes[i, 1])), len(nodes)-1)
        
        if valid_idx < len(nodes) - 1 and valid_idx - fit_length >= 0:
            p_edge = nodes[valid_idx]
            p_inner = nodes[valid_idx - fit_length]
            
            # Calculate vector pointing OUTWARD toward the boundary
            dy = p_edge[0] - p_inner[0]
            dx = p_edge[1] - p_inner[1]
            length = np.hypot(dy, dx)
            
            if length > 0:
                dy, dx = dy / length, dx / length
                new_pts = []
                cy, cx = p_edge[0], p_edge[1]
                
                # Step outward pixel-by-pixel until hitting the true image boundary
                while 0 <= cy < max_y and 0 <= cx < max_x:
                    cy += dy
                    cx += dx
                    if 0 <= cy < max_y and 0 <= cx < max_x:
                        new_pts.append((int(cy), int(cx)))
                        
                # Append the new extrapolated tail to the main body array
                nodes = np.vstack((nodes[:valid_idx+1], new_pts))
                
    return [tuple(int(coord) for coord in p) for p in nodes]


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
    label_img = measure.label(seg)
    props = measure.regionprops(label_img)
    if len(props) == 0:
        return np.zeros(seg.shape, np.bool)
    main_label = max(props, key=lambda p: p.area).label
    seg = (label_img == main_label)
    seg = morphology.isotropic_dilation(seg, r)
    return seg

def get_ske(seg, r=(r_erosion + r_dilation)):
    seg = morphology.isotropic_erosion(seg.copy(), r)
    ske = morphology.skeletonize(seg)
    return ske

def make_graph(ske):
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
    nodes_to_remove = [node for node, degree in G.degree() if degree > 2]
    G.remove_nodes_from(nodes_to_remove)
    try:
        largest_subgraph = max(nx.connected_components(G), key=len)
    except ValueError: #max()np.iterablee argument is empty
        largest_subgraph = []
    return G.subgraph(largest_subgraph)

def follow_nodes(G):
    start_node = next(node for node, degree in G.degree() if degree == 1)
    nodes_in_order = list(nx.bfs_edges(G, source=start_node))
    ordered_nodes = [start_node] + [v for u, v in nodes_in_order]
    return ordered_nodes

def visualize_frame(seg, nodes, spline_dilation=4):
    out = np.zeros(seg.shape, np.bool)
    for node in nodes:
        out[node] = True
    out = morphology.isotropic_dilation(out, spline_dilation)
    return np.logical_and(seg, np.logical_not(out))

def main():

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
                nodes = extrapolate_boundary_spline(nodes, frame.shape, margin=45, fit_length=30)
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
