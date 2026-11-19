"""Synthetic-data tests; run with `pytest tests/` or `python tests/test_nirseg.py`.

No GPU, real data or SAM needed. The training smoke test uses a tiny UNet on 64x64 crops.
"""
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nirseg import metrics as M  # noqa: E402
from nirseg.build import build_dataset, load_manifest  # noqa: E402
from nirseg.data import split_by_recording  # noqa: E402
from nirseg.labelme_io import labelme_to_mask, masks_to_labelme  # noqa: E402
from nirseg.model import UNet2D, infer_arch, load_unet, save_weights  # noqa: E402
from nirseg.preprocess import pad_to_multiple, preprocess_nir, unpad  # noqa: E402
from nirseg.worm_filter import WORM_PARAMS, select_worm_masks  # noqa: E402

H, W = 180, 240


def worm_mask(h=H, w=W, phase=0.0, thick=7, amp=18, x0=30, x1=210, yc=None):
    """Sinusoidal tube - a cartoon worm."""
    m = np.zeros((h, w), np.uint8)
    yc = h // 2 if yc is None else yc
    xs = np.arange(x0, x1)
    ys = (yc + amp * np.sin(xs / 25.0 + phase)).astype(int)
    for x, y in zip(xs, ys):
        cv2.circle(m, (int(x), int(y)), thick, 1, -1)
    return m


def frame_from_mask(m, seed=0):
    rng = np.random.default_rng(seed)
    img = 150 + rng.normal(0, 5, m.shape)
    img[m > 0] -= 70
    return np.clip(img, 0, 255).astype(np.uint8)


def make_label_root(root, recs=("date-20250101_strain-A_worm001", "date-20250102_strain-B_worm002",
                                "date-20250103_strain-C_worm003"), n=4):
    for r, rec in enumerate(recs):
        d = Path(root) / rec
        d.mkdir(parents=True)
        for k in range(n):
            m = worm_mask(phase=k + r)
            img = frame_from_mask(m, seed=10 * r + k)
            cv2.imwrite(str(d / f"{k * 10}.png"), img)
            masks_to_labelme([m] if k else [], f"{k * 10}.png", img.shape, d / f"{k * 10}.json")
    (Path(root) / "unlabeled_x").mkdir()
    return list(recs)


# ----------------------------------------------------------------------------- tests
def test_preprocess_and_pad():
    img = np.random.default_rng(0).uniform(0, 255, (37, 51))
    z = preprocess_nir(img, "zscore")
    assert abs(z.mean()) < 1e-5 and abs(z.std() - 1) < 1e-4
    p, pads = pad_to_multiple(z, 16)
    assert p.shape == (48, 64)
    assert np.allclose(unpad(p, pads), z)


def test_model_roundtrip_and_odd_size(tmp=None):
    tmp = Path(tmp or tempfile.mkdtemp())
    m = UNet2D(n_feature=4, bilinear=False)
    path = save_weights(m.state_dict(), tmp / "w.pt", meta={"note": "x"})
    assert infer_arch(torch.load(path)) == dict(n_ch_in=1, n_class=1, n_feature=4, bilinear=False)
    assert json.loads(path.with_suffix(".json").read_text())["arch"]["n_feature"] == 4
    m2 = load_unet(path)
    with torch.no_grad():
        y = m2(torch.zeros(1, 1, 61, 77))       # not a multiple of 16, like 732x968
    assert y.shape == (1, 1, 61, 77)


def test_labelme_roundtrip(tmp=None):
    tmp = Path(tmp or tempfile.mkdtemp())
    m = worm_mask()
    masks_to_labelme([m], "a.png", m.shape, tmp / "a.json")
    back, info = labelme_to_mask(tmp / "a.json")
    assert info["n_polygons"] == 1 and info["json_hw"] == m.shape
    assert M.iou(back, m) > 0.95


def test_metrics_basic():
    m = worm_mask().astype(bool)
    r = M.frame_metrics(m, m)
    assert r["dice"] == 1 and r["boundary_f1"] == 1 and r["hd95_px"] == 0
    assert r["centerline_dist_px"] == 0 and not M.is_failure(r)
    assert M.dice(m, np.zeros_like(m)) == 0
    # a big blob elsewhere wins the largest-component vote -> pipeline would track the wrong thing
    bad = m.copy()
    bad[5:60, 5:120] = True
    bad[m] = False
    bad |= worm_mask(thick=2).astype(bool) & ~m   # thin fragments of the worm
    r2 = M.frame_metrics(bad, m)
    assert r2["dice_clean"] < 0.5 and M.is_failure(r2)
    # speck removed by clean_mask
    sp = m.copy(); sp[0:3, 0:3] = True
    assert M.n_components(sp) == 1 and M.clean_mask(sp).sum() == M.clean_mask(m).sum()


def test_worm_filter_prefers_worm_over_bubble():
    h, w = 732, 968
    worm = worm_mask(h, w, thick=20, amp=50, x0=150, x1=650).astype(bool)   # ~35k px, 38 px wide
    bubble = np.zeros((h, w), np.uint8)
    cv2.circle(bubble, (480, 120), 95, 1, 12)          # thin ring, like a bubble rim
    raw = [{"segmentation": worm, "predicted_iou": 0.9},
           {"segmentation": bubble.astype(bool), "predicted_iou": 0.95}]
    out = select_worm_masks(raw, WORM_PARAMS)
    assert len(out) == 1 and M.iou(out[0]["segmentation"], worm) > 0.9


def test_split_by_recording_no_leak():
    man = pd.DataFrame({"dataset": np.repeat(list("abcdef"), [10, 10, 10, 5, 5, 5])})
    s = split_by_recording(man, test_datasets=["f"], val_frac=0.2, seed=1)
    sets = {k: set(man.iloc[v]["dataset"]) for k, v in s.items()}
    assert sets["test"] == {"f"}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"])
    assert len(s["val"]) >= 0.2 * 40 and len(sets["train"]) >= 1
    s2 = split_by_recording(man, val_datasets=["a"])
    assert set(man.iloc[s2["val"]]["dataset"]) == {"a"}


def test_build_manifest_and_flags(tmp=None):
    tmp = Path(tmp or tempfile.mkdtemp())
    recs = make_label_root(tmp / "labels")
    man = build_dataset(tmp / "labels", tmp / "cur", sheets=True)
    assert set(man["dataset"]) == set(recs)               # unlabeled_ skipped
    assert (man["flags"].str.contains("empty_mask")).sum() == 3   # frame 0 of each is empty
    kept = load_manifest(tmp / "cur")
    assert len(kept) == 9 and kept["sample_id"].str.contains("__").all()
    assert all(Path(p).exists() for p in kept["mask_path"])
    assert (tmp / "cur" / "qc" / f"{recs[0]}.png").exists()


def test_train_and_validate_smoke(tmp=None):
    from nirseg.train import FinetuneConfig, finetune
    from nirseg.validate import run_validation
    tmp = Path(tmp or tempfile.mkdtemp())
    recs = make_label_root(tmp / "labels")
    build_dataset(tmp / "labels", tmp / "cur", sheets=False)
    torch.manual_seed(0)
    init = save_weights(UNet2D(n_feature=4).state_dict(), tmp / "init.pt")
    cfg = FinetuneConfig(curated_dir=str(tmp / "cur"), init_weights=str(init),
                         out_dir=str(tmp / "run"), epochs=2, crop_size=(64, 64),
                         lr_encoder=1e-3, lr_decoder=1e-3, num_workers=0, device="cpu",
                         test_datasets=[recs[2]], val_datasets=[recs[1]], checkpoint_freq=1)
    summ = finetune(cfg)
    run = tmp / "run"
    for f in ("weights.pt", "weights.json", "history.csv", "split.json", "curves.png",
              "checkpoint.pt", "validation/val/per_frame.csv", "validation/test/paired.csv"):
        assert (run / f).exists(), f
    split = json.loads((run / "split.json").read_text())
    assert split["test"]["datasets"] == [recs[2]] and split["val"]["datasets"] == [recs[1]]
    assert set(summ["test"]) == {"init", "finetuned"}
    man = load_manifest(tmp / "cur")
    res = run_validation({"a": str(init), "b": str(run / "weights.pt")}, man, tmp / "val",
                         device="cpu", gallery_k=2)
    assert len(res["per_frame"]) == 2 * len(man)
    assert (tmp / "val" / "worst_b.png").exists()


def test_video_qc_smoke(tmp=None):
    import h5py
    from nirseg.video_qc import video_qc
    tmp = Path(tmp or tempfile.mkdtemp())
    frames = np.stack([frame_from_mask(worm_mask(phase=0.1 * t), seed=t) for t in range(12)])
    frames[7] = 150                                     # blank frame -> 'empty' flag
    with h5py.File(tmp / "rec.h5", "w") as f:
        f["img_nir"] = frames
    w = save_weights(UNet2D(n_feature=4).state_dict(), tmp / "w.pt")
    df, summ = video_qc(tmp / "rec.h5", {"m1": w, "m2": w}, tmp / "qc", step=1, chunk=5,
                        device="cpu", min_gap=1)
    assert len(df) == 24 and (tmp / "qc" / "hard_frames.csv").exists()
    assert (df["iou_between_models"].dropna() == 1).all()


def test_select_frames_and_extract(tmp=None):
    import h5py
    from nirseg.extract import existing_frames, extract_frames, select_frames
    tmp = Path(tmp or tempfile.mkdtemp())
    with h5py.File(tmp / "r.h5", "w") as f:
        f["img_nir"] = np.zeros((500, 20, 30), np.uint8)
    h5 = tmp / "r.h5"
    u = select_frames("x", "uniform", 5, h5_path=h5)
    assert u == [0, 125, 250, 374, 499]
    r = select_frames("x", "random", 10, min_gap=20, skip=[100], h5_path=h5, seed=3)
    assert len(r) == 10 and min(np.diff(r)) >= 20 and all(abs(f - 100) >= 20 for f in r)
    assert select_frames("x", "frames", frames=[3, 3, 999], h5_path=h5) == [3]
    extract_frames("x", tmp / "raw", frames=[3, 7], h5_path=h5, source="manual")
    extract_frames("x", tmp / "raw", frames=[3, 9], h5_path=h5, source="manual")
    assert existing_frames("x", tmp / "raw") == {3, 7, 9}
    log = pd.read_csv(tmp / "raw" / "x" / "selection.csv")
    assert log["frame"].tolist() == [3, 7, 9]


def test_labelme_handoff_roundtrip(tmp=None):
    import zipfile
    from nirseg.handoff import export_for_labelme, import_from_labelme, label_status
    from nirseg.splits import assign, load_splits, split_lists
    tmp = Path(tmp or tempfile.mkdtemp())
    root = tmp / "labels"
    recs = make_label_root(root)
    # pretend SAM made recs[0]'s labels: keep untouched copies in _sam_raw
    raw = root / "_sam_raw" / recs[0]
    raw.mkdir(parents=True)
    for j in (root / recs[0]).glob("*.json"):
        (raw / j.name).write_text(j.read_text())
    man = build_dataset(root, tmp / "cur", sheets=False)
    assert man[man["dataset"] == recs[0]]["excluded"].all()          # not reviewed yet
    z = export_for_labelme([recs[0]], root)
    names = zipfile.ZipFile(z).namelist()
    assert f"{recs[0]}/10.json" in names and f"{recs[1]}/10.json" not in names
    # "labelme": edit frame 10, leave 20 alone, zip with Windows separators + top folder
    out = tmp / "cleaned.zip"
    with zipfile.ZipFile(z) as zin, zipfile.ZipFile(out, "w") as zo:
        for n in names:
            b = zin.read(n)
            if n.endswith("10.json"):
                d = json.loads(b); d["shapes"][0]["points"][0][0] += 5; d["imageData"] = "xx"
                b = json.dumps(d).encode()
            zo.writestr("cleaned\\" + n.replace("/", "\\"), b)
    df = import_from_labelme(out, root)
    st = df.set_index("frame")["status"]
    assert st["10"] == "updated" and st["20"] == "unchanged"
    assert json.loads((root / recs[0] / "10.json").read_text())["imageData"] is None
    assert any((root / "_handoff" / "backups").rglob("10.json"))
    stat = label_status(root, datasets=recs)
    assert stat.loc[recs[0], "pending_review"] == 0 and stat.loc[recs[0], "edited"] == 1
    man = build_dataset(root, tmp / "cur", sheets=False)
    assert (~man[man["dataset"] == recs[0]]["excluded"]).sum() == 3   # only empty frame 0 out
    assign(tmp / "s.json", recs[2], "test")
    assert split_lists(load_splits(tmp / "s.json"), recs) == ([recs[0], recs[1]], [], [recs[2]])


if __name__ == "__main__":
    torch.set_num_threads(1)
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc(); print(f"FAIL {name}: {e}")
    sys.exit(fails)
