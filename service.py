"""Loopback-only batched search. Files supplied by the caller are decoded in memory."""
import argparse
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, ImageOps
import uvicorn

from photos import Gallery, encode_batch, load_model


def decode(upload):
    buf = upload.file.read(8 * 1024 * 1024 + 1)
    if len(buf) > 8 * 1024 * 1024:
        raise HTTPException(413, "Each query must be at most 8 MiB.")
    try:
        with Image.open(BytesIO(buf), formats=["JPEG", "PNG", "WEBP"]) as im:
            if im.width * im.height > 8_000_000:
                raise HTTPException(413, "Reduce the image below eight megapixels.")
            if getattr(im, "is_animated", False):
                raise HTTPException(422, "Submit individual frames.")
            return ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Expected a readable JPEG, PNG or WebP image.") from exc


def create_app(model, gallery):
    app = FastAPI(title="Local image retrieval", docs_url=None, redoc_url=None)
    slots, worker = BoundedSemaphore(3), BoundedSemaphore(1)

    @app.get("/health")
    def health():
        return {"images": len(gallery.paths), "batch_limit": 8}

    @app.post("/search")
    def search(files: list[UploadFile] = File(...),
               k: int = Query(5, ge=1),
               policy: Literal["member", "rank", "full"] = "member",
               threshold: float = Query(8.91324209248109, ge=0, le=255)):
        """Return one result per input, preserving file order."""
        if k > len(gallery.paths) or not 1 <= len(files) <= 8:
            raise HTTPException(422, "Use at most eight files and k <= gallery size.")
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Queue full. Retry later.", headers={"Retry-After": "1"})
        entered = perf_counter()
        try:
            with worker:
                start = perf_counter()
                images = [decode(f) for f in files]
                decoded = perf_counter()
                vectors = encode_batch(model, images)
                encoded = perf_counter()
                results = [gallery.find(im, q, k, policy, threshold)
                           for im, q in zip(images, vectors, strict=True)]
                done = perf_counter()
        finally:
            slots.release()
        marks = [entered, start, decoded, encoded, done]
        timing = {key: round((right - left) * 1000, 3)
                  for key, left, right in zip(["queue", "decode", "encode", "search_and_verify"],
                                               marks[:-1], marks[1:], strict=True)}
        return {"k": k, "policy": policy, "batch_ms": timing, "results": results}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gallery", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8772)
    parser.add_argument("--bits", type=int, default=4)
    args = parser.parse_args()
    model, fingerprint = load_model(args.weights)
    gallery = Gallery(args.gallery, args.index, fingerprint, args.bits)
    uvicorn.run(create_app(model, gallery), host="127.0.0.1", port=args.port,
                access_log=False, limit_concurrency=16)


if __name__ == "__main__":
    main()
