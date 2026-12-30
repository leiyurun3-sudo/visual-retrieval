"""Compare decision agreement and top-k agreement using local NumPy arrays."""
import argparse
import json
from collections import defaultdict
import numpy as np
from retrieval import bounds, decide


def run(x, queries, relevant, k, bits, cells, probes):
    if x.ndim not in (2, 3) or queries.ndim != x.ndim or x.shape[-1] != queries.shape[-1]:
        raise ValueError("use image matrices or fixed-length multi-vector pages")
    if not len(queries) or not 1 <= k <= len(x):
        raise ValueError("need queries and 1 <= k <= gallery size")
    if relevant.shape != (len(queries), len(x)) or not np.isin(relevant, [0, 1]).all():
        raise ValueError("supply a binary query-by-item relevance matrix")
    alternatives = {}
    if cells:
        if x.ndim != 2 or not 1 <= probes <= cells <= len(x):
            raise ValueError("IVF is for single vectors, with 1 <= probes <= cells <= N")
        import faiss
        faiss.omp_set_num_threads(1)
        vectors, q = (np.ascontiguousarray(a, dtype=np.float32) for a in (x, queries))
        flat = faiss.IndexFlatIP(vectors.shape[1])
        ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(vectors.shape[1]), vectors.shape[1],
                                  cells, faiss.METRIC_INNER_PRODUCT)
        ivf.train(vectors)
        ivf.nprobe = probes
        for key, index in (("flat32", flat), ("ivf", ivf)):
            index.add(vectors)
            alternatives[key] = index.search(q, k)[1]
    totals = defaultdict(lambda: dict(changed_sets=0, changed_answers=0, short_lists=0))
    work = defaultdict(lambda: dict(score_reads=0, predicate_calls=0))
    for i, query in enumerate(queries):
        coarse, upper, read = bounds(query, x, bits)
        actual = np.asarray([read(j) for j in range(len(x))])
        if np.any(actual > upper):
            raise ArithmeticError("upper bound failed on the evaluation gallery")
        top = np.argsort(-actual, kind="stable")[:k]
        check = relevant[i].__getitem__
        truth = bool(relevant[i, top].any())
        for mode in ("full", "rank", "member"):
            output = decide(upper, read, check, k, mode)
            if output.found != truth or (output.found and output.witness not in top):
                raise AssertionError(f"decision disagrees on query {i}")
            work[mode]["score_reads"] += len(output.reads)
            work[mode]["predicate_calls"] += len(output.checks)
        ranks = {key: ids[i] for key, ids in alternatives.items()}
        ranks["quantized"] = np.argsort(-coarse, kind="stable")[:k]
        for key, ids in ranks.items():
            ids = ids[ids >= 0]
            totals[key]["short_lists"] += int(len(ids) < k)
            totals[key]["changed_sets"] += int(set(ids) != set(top))
            totals[key]["changed_answers"] += int(bool(relevant[i, ids].any()) != truth)
    return dict(queries=len(queries), gallery=len(x), k=k, bits=bits, comparisons=totals, work=work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", help="npz with gallery, queries and relevant")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--cells", type=int, default=0, help="enable Faiss image baselines")
    parser.add_argument("--probes", type=int, default=1)
    args = parser.parse_args()
    if args.file:
        with np.load(args.file, allow_pickle=False) as data:
            arrays = [data[key] for key in ("gallery", "queries", "relevant")]
    else:
        print("Illustrative multi-vector example with simulated labels")
        rng = np.random.default_rng(28)
        arrays = [rng.normal(size=(48, 9, 16)), rng.normal(size=(20, 3, 16)),
                  rng.random((20, 48)) < .12]
    print(json.dumps(run(*arrays, args.k, args.bits, args.cells, args.probes), indent=2))


if __name__ == "__main__":
    main()
