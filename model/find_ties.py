"""Find images where two digits get exactly the same top score.

    python3 model/find_ties.py

Why: the argmax rule says that when two scores tie, the lower digit wins.
Real handwritten digits never produce an exact tie, so no test ever checks
that rule, and fault injection showed a broken tie-break goes unnoticed.

This blends random pairs of test digits (some of one, some of the other)
and runs them through the reference model until it finds 3 images whose
top two scores are identical. Saves them to data/tie_images.npy for
the test_argmax_tie test.

If you retrain the network, run this again: the ties depend on the weights.
"""

import os

import numpy as np

from nn import HERE, infer_int, load_data, load_params, quantise_input


def main():
    p = load_params()
    (_, _), (xte, _) = load_data()
    rng = np.random.default_rng(123)
    found, tried = [], 0
    while len(found) < 3 and tried < 2_000_000:
        i = rng.integers(0, len(xte), 20000)
        j = rng.integers(0, len(xte), 20000)
        a = rng.random((20000, 1))
        img = np.clip(a * xte[i] + (1 - a) * xte[j], 0, 255).astype(np.uint8)
        scores, _, _ = infer_int(quantise_input(img), p)
        top2 = np.sort(scores, axis=1)[:, -2:]
        found += [img[t] for t in np.where(top2[:, 0] == top2[:, 1])[0]]
        tried += 20000
    if len(found) < 3:
        raise SystemExit(f"only found {len(found)} ties in {tried:,} tries")
    out = os.path.join(HERE, "..", "data", "tie_images.npy")
    np.save(out, np.stack(found[:3]))
    for n, img in enumerate(found[:3]):
        s = infer_int(quantise_input(img[None]), p)[0][0]
        top = [int(t) for t in np.flatnonzero(s == s.max())]
        print(f"tie image {n}: digits {top} both score {s.max()}")
    print(f"searched {tried:,} blended images, saved 3 to data/tie_images.npy")


if __name__ == "__main__":
    main()
