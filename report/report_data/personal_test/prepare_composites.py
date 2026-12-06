"""Align each AI edit to its original, find the edited region, build competition-style composites."""
import sys, json
from pathlib import Path
import numpy as np, cv2
cv2.setNumThreads(4)
from PIL import Image

root = Path(sys.argv[1]); out = root / "results"; out.mkdir(exist_ok=True)
info = {}
for person in sorted(p for p in root.iterdir() if p.is_dir() and p.name != "results"):
    files = sorted(person.glob("*"))
    orig_p = next(f for f in files if f.stem == "original")
    edit_p = next(f for f in files if f.stem != "original")
    orig = np.asarray(Image.open(orig_p).convert("RGB"))
    edit = np.asarray(Image.open(edit_p).convert("RGB"))
    H, W = orig.shape[:2]
    # 1. align: SIFT on both, homography edited -> original frame
    g1 = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY); g2 = cv2.cvtColor(edit, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(8000)
    k1, d1 = sift.detectAndCompute(g1, None); k2, d2 = sift.detectAndCompute(g2, None)
    m = cv2.BFMatcher().knnMatch(d2, d1, k=2)
    good = [a for a, b in m if a.distance < 0.75 * b.distance]
    src = np.float32([k2[a.queryIdx].pt for a in good]); dst = np.float32([k1[a.trainIdx].pt for a in good])
    Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    warped = cv2.warpPerspective(edit, Hm, (W, H), flags=cv2.INTER_LANCZOS4)
    valid = cv2.warpPerspective(np.ones(edit.shape[:2], np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    # 2. photometric match: per-channel linear fit warped -> original on valid pixels
    wm = warped.astype(np.float64).copy()
    for c in range(3):
        w, o = wm[..., c][valid], orig[..., c][valid].astype(np.float64)
        wm[..., c] = (wm[..., c] - w.mean()) / (w.std() + 1e-6) * o.std() + o.mean()
    wm = np.clip(wm, 0, 255)
    # 3. difference -> mask (blurred Lab distance, threshold, clean up, keep big components)
    lab1 = cv2.cvtColor(orig, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab2 = cv2.cvtColor(wm.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    sig = max(H, W) / 300
    diff = cv2.GaussianBlur(np.linalg.norm(lab1 - lab2, axis=-1), (0, 0), sig)
    diff[~valid] = 0
    thr = max(12.0, np.percentile(diff[valid], 50) * 4)
    mask = (diff > thr).astype(np.uint8)
    k = int(max(H, W) / 150) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3 * k, 3 * k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 0.003 * H * W]
    mask = np.isin(lab, keep).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    mask = cv2.drawContours(np.zeros_like(mask), cnts, -1, 1, -1)          # fill holes
    # 4. composite: original outside the mask, the editor's pixels (warped, not colour-matched) inside
    comp = np.where(mask[..., None] > 0, warped, orig).astype(np.uint8)
    d = out / person.name; d.mkdir(exist_ok=True)
    Image.fromarray(comp).save(d / "composite.png")
    Image.fromarray(comp).save(d / "composite_q90.jpg", quality=90)
    Image.fromarray(mask * 255).save(d / "gt_mask.png")
    Image.fromarray(np.clip(diff * 4, 0, 255).astype(np.uint8)).save(d / "diff.png")
    # gt mask in the edited image's own frame, for scoring the direct test
    eh, ew = edit.shape[:2]
    Image.fromarray(cv2.warpPerspective(mask * 255, np.linalg.inv(Hm), (ew, eh), flags=cv2.INTER_NEAREST)).save(d / "gt_mask_editframe.png")
    info[person.name] = {"original": str(orig_p.name), "edited": str(edit_p.name), "orig_size": [W, H], "edit_size": [ew, eh],
                         "matches": len(good), "inliers": int(inl.sum()), "scale": float(np.sqrt(abs(np.linalg.det(Hm[:2, :2])))),
                         "threshold": float(thr), "mask_frac": float(mask.mean()), "components": len(keep)}
    print(person.name, info[person.name], 'diff pct50/90/99:', np.percentile(diff[valid], [50, 90, 99]).round(1))
json.dump(info, open(out / "prepare.json", "w"), indent=1)
