"""Rebuild the small public collection example used on the project page."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import torch
from photos import encode, features, image, residual
from retrieval import bounds, decide

# Public-domain prints, The Metropolitan Museum of Art Open Access.
PRINTS = {
    "JP1847": (45434, "DP130155"), "JP2569": (39799, "DP141042"),
    "JP2972": (56353, "DP141067"), "JP10": (36491, "DP141063"),
    "JP1288": (55228, "DP141000"), "JP2976": (56373, "DP141071"),
}
REGIONS = {
    "wave": (86, 20, 368, 208), "fuji": (276, 187, 540, 363),
    "boat": (10, 170, 223, 312), "title": (0, 0, 204, 136),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=Path("prints"))
    parser.add_argument("--fetch", action="store_true", help="download six museum files")
    parser.add_argument("--out", type=Path, default=Path("prints.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    if args.fetch:
        args.images.mkdir(exist_ok=True)
        for key, (_, code) in PRINTS.items():
            path = args.images / (key + ".jpg")
            if path.exists():
                continue
            url = f"https://images.metmuseum.org/CRDImages/as/web-large/{code}.jpg"
            with urlopen(url, timeout=30) as response:
                data = response.read()
            with path.open("xb") as f:
                f.write(data)
    model = torch.jit.load(BytesIO(args.weights.read_bytes()), map_location="cpu").eval()
    labels = list(PRINTS)
    images = [image(args.images / (i + ".jpg")) for i in labels]
    gallery = np.stack([encode(model, im) for im in images])
    descriptors = [features(im.copy()) for im in images]
    result = dict(collection={key: val[0] for key, val in PRINTS.items()}, crops={})
    for label, box in REGIONS.items():
        crop = images[0].crop(box)
        q = encode(model, crop)
        region = features(crop)
        coarse, upper, score = bounds(q, gallery, 4)
        errors = [residual(d, region) for d in descriptors]
        valid = [err is not None and err <= 8.91324209248109 for err in errors]
        records = [dict(id=key, score=score(i), upper=float(upper[i]), coarse=float(coarse[i]),
                        residual=errors[i], passed=valid[i]) for i, key in enumerate(labels)]
        modes = {}
        for mode in ("member", "rank", "full"):
            answer = decide(upper, score, valid.__getitem__, 3, mode)
            modes[mode] = dict(reads=[labels[i] for i in answer.reads],
                               checks=[labels[i] for i in answer.checks],
                               witness=labels[answer.witness] if answer.found else None)
        result["crops"][label] = dict(box=box, rows=sorted(records, key=lambda row: -row["score"]),
                                      modes=modes)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
