"""Read full scores only when needed for a verified top-k decision.

All ties prefer the earlier input row. A returned witness belongs to the top k;
only policy='rank' (or 'full') identifies the first passing row by score.
"""
from bisect import insort
from dataclasses import asdict, dataclass
import json
import operator
import numpy as np


@dataclass(frozen=True)
class Answer:
    found: bool
    witness: int | None
    reads: tuple[int, ...]
    checks: tuple[int, ...]


def decide(upper, score, verify, k=5, policy="member"):
    """Use an upper bound per row and two callbacks on local, stable row IDs.

    Bounds on *all* records must hold, including rows never read. The caller
    supplies a fixed verification rule. A miss entails k failed verifications.
    """
    upper = np.asarray(upper, dtype=np.float64)
    k = operator.index(k)
    if upper.ndim != 1 or not 1 <= k <= upper.size or not np.isfinite(upper).all():
        raise ValueError("expected finite bounds and 1 <= k <= gallery size")
    if policy not in ("full", "rank", "member"):
        raise ValueError("expected full, rank or member")
    order = np.argsort(-upper, kind="stable").tolist()
    reads, checks, checked, best = [], [], set(), []

    def result(row=None):
        return Answer(row is not None, row, tuple(reads), tuple(checks))

    for depth, row in enumerate(order, start=1):
        val = float(score(row))
        if not np.isfinite(val) or val > upper[row]:
            raise ValueError(f"invalid score or broken bound at row {row}")
        reads.append(row)
        insort(best, (-val, row))
        if len(best) > k:
            best.pop()
        if policy == "full" and depth != len(order):
            continue

        for position, key in enumerate(best):
            candidate = key[1]
            if candidate in checked:
                continue
            # A top-k member can tolerate k-1-position further outrankers.
            # The first bound beyond those is the only one we need to inspect.
            allowed = k - 1 - position if policy == "member" else 0
            if depth + allowed < len(order):
                other = order[depth + allowed]
                if (-upper[other], other) < key:
                    break
            checks.append(candidate)
            checked.add(candidate)
            if verify(candidate):
                return result(candidate)
            if len(checked) == k:
                return result()
    raise RuntimeError("incomplete traversal")


def bounds(query, gallery, bits=4, batch=128):
    """Inner product for images or sum of token maxima for multi-vector pages.

    Input is (D,), (N,D) or (Q,D), (N,P,D). Use ordinary model embeddings.
    The reference calculation uses float64 with a scale-aware roundoff guard.
    """
    q = np.asarray(query, dtype=np.float64)
    x = np.asarray(gallery)
    if q.ndim == 1 and x.ndim == 2:
        q, x = q[None, :], x[:, None, :]
    if q.ndim != 2 or x.ndim != 3 or x.shape[-1] != q.shape[-1]:
        raise ValueError("incompatible query and gallery dimensions")
    if not q.size or not x.size or bits not in (2, 3, 4, 6, 8) or batch < 1:
        raise ValueError("empty input, invalid bit depth or batch size")
    if not np.isfinite(q).all():
        raise ValueError("non-finite query")
    cap = 2 ** (bits - 1) - 1
    qnorm = np.linalg.norm(q, axis=1)
    coarse, upper = [], []
    for start in range(0, len(x), batch):
        block = np.asarray(x[start:start + batch], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError("non-finite embedding")
        scale = np.max(np.abs(block), axis=-1, keepdims=True) / cap
        scale[scale == 0] = 1
        approx = np.rint(block / scale).clip(-cap, cap) * scale
        radius = np.linalg.norm(block - approx, axis=2)
        magnitude = np.linalg.norm(block, axis=2) + radius
        dots = approx @ q.T
        slack = 32 * np.finfo(float).eps * (q.shape[1] + len(q) + 1)
        ceiling = dots + (radius + slack * magnitude)[:, :, None] * qnorm + slack
        coarse.extend(dots.max(axis=1).sum(axis=1))
        upper.extend(ceiling.max(axis=1).sum(axis=1))

    def score(row):
        exact = np.asarray(x[row], dtype=np.float64) @ q.T
        return float(exact.max(axis=0).sum())

    return np.asarray(coarse), np.asarray(upper), score


def example():
    # The five-row worked example in README.md. See prints.py for the live site data.
    names = ["A", "B", "C", "D", "E"]
    upper = [.94, .92, .90, .70, .62]
    exact = [.81, .87, .76, .68, .53]
    for mode in ("full", "rank", "member"):
        result = decide(upper, exact.__getitem__, lambda i: i in (0, 1), 3, mode)
        record = asdict(result)
        record["witness"] = names[result.witness] if result.found else None
        for field in ("reads", "checks"):
            record[field] = [names[i] for i in record[field]]
        print(mode, json.dumps(record))


if __name__ == "__main__":
    example()
