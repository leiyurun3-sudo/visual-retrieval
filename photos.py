"""Build a local image collection once. Search without sending images off device."""
import argparse
from io import BytesIO
from dataclasses import asdict
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import torch

from retrieval import bounds, decide


def image(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def encode(model, im):
    rgb = im.resize((320, 320), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
    mean = x.new_tensor([.485, .456, .406])[:, None, None]
    std = x.new_tensor([.229, .224, .225])[:, None, None]
    with torch.inference_mode():
        vector = model(((x - mean) / std).unsqueeze(0)).float()
        return torch.nn.functional.normalize(vector, dim=1)[0].numpy()


def features(im):
    im.thumbnail((512, 512), Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
    keys, desc = cv2.SIFT_create(nfeatures=500).detectAndCompute(gray, None)
    return gray, np.asarray([k.pt for k in keys], dtype=np.float32), desc


def residual(candidate, query):
    a, x, d = candidate
    b, y, e = query
    if min(len(x), len(y)) < 8:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d, e, k=2)
    kept = [(i.queryIdx, i.trainIdx) for i, j in pairs if i.distance < .75 * j.distance]
    if len(kept) < 8:
        return None
    left, right = np.asarray(kept).T
    cv2.setRNGSeed(17)
    hom, mask = cv2.findHomography(x[left], y[right], cv2.RANSAC, 3.0,
                                   maxIters=2000, confidence=.995)
    if hom is None or mask.sum() < 8:
        return None
    shape = b.shape[1], b.shape[0]
    inside = cv2.warpPerspective(np.full_like(a, 255), hom, shape) == 255
    if inside.mean() < .33:
        return None
    u = cv2.warpPerspective(a, hom, shape)[inside].astype(float)
    v = b[inside].astype(float)
    u -= u.mean()
    v -= v.mean()
    gain = np.clip(np.mean(u * v) / max(1e-9, np.mean(u * u)), .2, 3)
    return float(np.mean(np.abs(gain * u - v)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "find"])
    parser.add_argument("gallery", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("--weights", type=Path, required=True, help="trusted SSCD TorchScript file")
    parser.add_argument("--query", type=Path)
    parser.add_argument("--threshold", type=float, default=8.91324209248109)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--policy", choices=["full", "rank", "member"], default="member")
    args = parser.parse_args()
    if args.mode == "find" and args.query is None:
        parser.error("find needs --query")
    root = args.gallery.resolve(strict=True)
    if not root.is_dir() or not np.isfinite(args.threshold) or args.threshold < 0:
        parser.error("expected a folder and a non-negative finite threshold")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    raw = args.weights.read_bytes()
    model = torch.jit.load(BytesIO(raw), map_location="cpu").eval()
    fingerprint = sha256(raw).hexdigest()
    del raw
    if args.mode == "build":
        files = sorted(f for f in root.rglob("*") if f.is_file()
                       and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".ppm"})
        if not files:
            parser.error("no supported images")
        rows = np.stack([encode(model, image(f)) for f in files])
        with args.index.open("xb") as stream:
            np.savez(stream, vectors=rows, paths=[f.relative_to(root).as_posix() for f in files],
                     encoder=fingerprint)
        print(f"Indexed {len(files)} images")
        return
    with np.load(args.index, allow_pickle=False) as idx:
        if idx["encoder"].item() != fingerprint:
            parser.error("use the same weights as the index")
        rows, paths = idx["vectors"], idx["paths"].tolist()
    query = image(args.query)
    _, upper, score = bounds(encode(model, query), rows, args.bits)
    ref = features(query)
    errors = {}

    @cache
    def check(i):
        path = (root / paths[i]).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("image path escapes gallery")
        err = residual(features(image(path)), ref)
        errors[paths[i]] = err
        return err is not None and err <= args.threshold

    out = decide(upper, score, check, args.k, args.policy)
    match = paths[out.witness] if out.found else None
    print(json.dumps(dict(**asdict(out), path=match, residuals=errors), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
