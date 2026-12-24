"""Layer 5b: copy-move forgery detection.

SIFT (ORB fallback) self-matching, DBSCAN on (position, offset), a RANSAC
similarity transform per cluster, then pixel-level verification of the warp.
Genuinely repeated objects (windows, tiles) can still match; inspect the lines.
"""
import cv2
import numpy as np
from sklearn.cluster import DBSCAN

from .common import LayerResult, data_uri, fit, gray_f32, where

MIN_INLIERS = 8


def _features(gray):
    if hasattr(cv2, "SIFT_create"):
        kp, des = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.01).detectAndCompute(gray, None)
        return kp, des, cv2.NORM_L2, "SIFT"
    kp, des = cv2.ORB_create(nfeatures=8000, fastThreshold=5).detectAndCompute(gray, None)
    return kp, des, cv2.NORM_HAMMING, "ORB"


def analyze(img: np.ndarray) -> LayerResult:
    r = LayerResult("cmfd", "Copy-Move Forgery Detection", "geometry")
    work = fit(img, 1600)
    scale = img.shape[1] / work.shape[1]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    kp, des, norm, algo = _features(gray)
    r.metrics = {"detector": algo, "keypoints": len(kp)}
    if des is None or len(kp) < 2 * MIN_INLIERS:
        return r.skip("Too few keypoints (flat or very small image).")

    min_dist = max(24, 0.04 * max(gray.shape))
    pairs = []
    for m in cv2.BFMatcher(norm).knnMatch(des, des, k=min(4, len(kp))):
        cand = [c for c in m if c.trainIdx != c.queryIdx]
        if len(cand) < 2 or cand[0].distance > 0.6 * cand[1].distance:
            continue
        p, q = np.array(kp[cand[0].queryIdx].pt), np.array(kp[cand[0].trainIdx].pt)
        if np.linalg.norm(p - q) < min_dist:
            continue
        if (q[0], q[1]) < (p[0], p[1]):          # canonical direction for the offset
            p, q = q, p
        pairs.append((*p, *q))
    pairs = np.unique(np.round(np.array(pairs), 1), axis=0) if pairs else np.empty((0, 4))
    r.metrics["candidate_pairs"] = len(pairs)

    canvas = work.copy()
    found = []
    if len(pairs) >= MIN_INLIERS:
        feats = np.c_[pairs[:, :2] * 0.35, pairs[:, 2:] - pairs[:, :2]]
        labels = DBSCAN(eps=max(25, 0.04 * max(gray.shape)), min_samples=4).fit(feats).labels_
        g = gray_f32(work)
        for lab in sorted(set(labels) - {-1}):
            c = pairs[labels == lab].astype(np.float32)
            if len(c) < MIN_INLIERS:
                continue
            M, inl = cv2.estimateAffinePartial2D(np.ascontiguousarray(c[:, :2]), np.ascontiguousarray(c[:, 2:]), method=cv2.RANSAC, ransacReprojThreshold=3)
            if M is None or inl.sum() < MIN_INLIERS:
                continue
            src, dst = c[inl.ravel() == 1, :2], c[inl.ravel() == 1, 2:]
            # verify: pixels under the source hull must match after warping
            hull = np.zeros(gray.shape, np.uint8)
            cv2.fillConvexPoly(hull, cv2.convexHull(src.astype(np.int32)), 1)
            if hull.sum() < 400:
                continue
            warped = cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
            a, b = g[hull == 1], warped[hull == 1]
            if a.std() < 4 or b.std() < 4:
                continue
            ncc = float(np.corrcoef(a, b)[0, 1])
            if ncc < 0.75:
                continue
            found.append((src, dst, ncc))

    for src, dst, ncc in found:
        for p, q in zip(src, dst):
            a, b = tuple(int(v) for v in p), tuple(int(v) for v in q)
            cv2.line(canvas, a, b, (212, 182, 6), 1, cv2.LINE_AA)
            cv2.circle(canvas, a, 3, (129, 185, 16), -1)
            cv2.circle(canvas, b, 3, (68, 68, 239), -1)
        boxes = []
        for pts, label in ((src, "clone region A"), (dst, "clone region B")):
            x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (68, 68, 239), 2)
            reg = {"x": int(x * scale), "y": int(y * scale), "w": int(w * scale), "h": int(h * scale),
                   "label": label}
            r.regions.append(reg)
            boxes.append(where(reg, img.shape))
        r.findings.append(f"Duplicated content: {len(src)} geometrically consistent keypoints link the "
                          f"{boxes[0]} with the {boxes[1]}; pixel correlation {ncc:.2f}.")
    r.maps["Copy-move matches"] = data_uri(canvas)
    best = max((len(f[0]) for f in found), default=0)
    r.metrics["verified_clusters"] = len(found)
    r.grade(min(0.65 + best / 100, 0.95) if found else 0.0)
    if not found:
        r.findings.append("No geometrically verified duplicated regions. Cloned flat areas may not yield keypoints.")
    return r
