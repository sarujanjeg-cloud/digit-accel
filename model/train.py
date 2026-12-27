"""Stage 2: train the network, then convert it to 8-bit integers.

    python3 model/train.py

Takes about a minute. Prints each step of the conversion so you can follow
it, and saves model/params.npz, which every later stage uses.
"""

import numpy as np
from sklearn.neural_network import MLPClassifier

from nn import N_HID, PARAMS, infer_int, load_data, load_params, quantise_input


def main():
    (xtr, ytr), (xte, yte) = load_data()

    # Train on exactly what the hardware will see (pixel >> 1), scaled to 0..1
    # because neural network training works best with small numbers.
    ftr = quantise_input(xtr) / 127.0
    fte = quantise_input(xte) / 127.0

    # ---------------------------------------------------------------------
    # Step 1: train a normal floating-point network
    # ---------------------------------------------------------------------
    clf = MLPClassifier(hidden_layer_sizes=(N_HID,), activation="relu",
                        alpha=1e-3, batch_size=64, learning_rate_init=2e-3,
                        max_iter=60, random_state=0)
    clf.fit(ftr, ytr)
    float_acc = clf.score(fte, yte)
    print(f"[1] float network accuracy: {float_acc * 100:.2f}% on 2000 test digits")

    W1, W2 = clf.coefs_[0].T, clf.coefs_[1].T         # (32, 784), (10, 32)
    B1, B2 = clf.intercepts_                          # (32,), (10,)
    print(f"    W1 range {W1.min():+.3f} to {W1.max():+.3f}, "
          f"W2 range {W2.min():+.3f} to {W2.max():+.3f}")

    # ---------------------------------------------------------------------
    # Step 2: weights to int8
    # Scale each matrix so its biggest weight becomes +-127, then round.
    # ---------------------------------------------------------------------
    sx = 127.0                                        # input: x_float * 127 = x_q
    sw1 = 127.0 / np.abs(W1).max()
    sw2 = 127.0 / np.abs(W2).max()
    w1 = np.rint(W1 * sw1).astype(np.int64)
    w2 = np.rint(W2 * sw2).astype(np.int64)
    print(f"[2] W1 scale {sw1:.1f}: weight {W1[0, 400]:+.4f} -> {w1[0, 400]:+d}")
    print(f"    W2 scale {sw2:.1f}")

    # ---------------------------------------------------------------------
    # Step 3: layer-1 biases to int32
    # The sum x_q * w1 is (x * 127) * (W1 * sw1), i.e. scaled by sx * sw1.
    # The bias has to be on that same scale to be added straight in.
    # ---------------------------------------------------------------------
    b1 = np.rint(B1 * sx * sw1).astype(np.int64)
    print(f"[3] layer-1 sums are scaled by {sx * sw1:.0f}, so bias "
          f"{B1[0]:+.4f} -> {b1[0]:+d}")

    # ---------------------------------------------------------------------
    # Step 4: choose the hidden layer's scale
    # Hidden values must fit 0..127. Map the 99.9th percentile of real hidden
    # values (on training data) to 127, so rare outliers clip instead of
    # squashing everything else towards 0.
    # ---------------------------------------------------------------------
    h_float = np.maximum(ftr @ W1.T + B1, 0)
    p999 = np.percentile(h_float[h_float > 0], 99.9)
    sh = 127.0 / p999
    print(f"[4] 99.9% of hidden values are below {p999:.2f}, "
          f"so hidden scale = {sh:.1f}")

    # ---------------------------------------------------------------------
    # Step 5: the rescale between layers as integer multiply + shift
    # acc1 is on scale sx*sw1, we want scale sh, so multiply by
    # ratio = sh / (sx * sw1), a small fraction. Hardware can't multiply by a
    # fraction, so use ratio ~= M1 / 2^S1 with M1 an integer. Pick the biggest
    # S1 that keeps M1 under 2^15 (fits 15 bits) for the best precision.
    # ---------------------------------------------------------------------
    ratio = sh / (sx * sw1)
    s1 = 0
    while ratio * (1 << (s1 + 1)) < (1 << 15):
        s1 += 1
    m1 = int(round(ratio * (1 << s1)))
    print(f"[5] ratio {ratio:.8f} ~= {m1} / 2^{s1} = {m1 / (1 << s1):.8f}")

    # ---------------------------------------------------------------------
    # Step 6: layer-2 biases on the scale of h * w2 = sh * sw2
    # ---------------------------------------------------------------------
    b2 = np.rint(B2 * sh * sw2).astype(np.int64)

    np.savez(PARAMS, w1=w1.astype(np.int8), b1=b1.astype(np.int32),
             w2=w2.astype(np.int8), b2=b2.astype(np.int32),
             m1=np.int64(m1), s1=np.int64(s1))

    # ---------------------------------------------------------------------
    # Step 7: check the integer network
    # ---------------------------------------------------------------------
    scores, h, digit = infer_int(quantise_input(xte), load_params())
    int_acc = (digit == yte).mean()
    agree = (digit == clf.predict(fte)).mean()
    print(f"[7] int8 network accuracy: {int_acc * 100:.2f}%")
    print(f"    int8 and float give the same answer on {agree * 100:.1f}% of test digits")
    print(f"    test digit 0: true {yte[0]}, int8 says {digit[0]}, scores {[int(s) for s in scores[0]]}")
    print("saved model/params.npz")


if __name__ == "__main__":
    main()