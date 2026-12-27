"""Stage 1: look at the data before doing anything with it.

    python3 model/explore_data.py

Prints what the dataset contains and saves two pictures in docs/:
  first_digits.png   the first 20 images with their labels
  average_digits.png the average of every image of each digit
"""

import os

import matplotlib

matplotlib.use("Agg")                     # draw to files, no screen needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
N_TRAIN = 8000                            # first 8,000 to train, last 2,000 to test

# --- Load -----------------------------------------------------------------
data = np.load(os.path.join(ROOT, "data", "mnist_10k.npz"))
images = data["images"]                   # shape (10000, 784): one row per image
labels = data["labels"]                   # shape (10000,): the true digit, 0-9

print(f"images: shape {images.shape}, type {images.dtype}, "
      f"values {images.min()} to {images.max()}")
print(f"labels: shape {labels.shape}, values {labels.min()} to {labels.max()}")

# Each image is 28 x 28 = 784 pixels stored as one long row.
# 0 is white background, 255 is full black ink.
print(f"pixels per image: {images.shape[1]} = 28 x 28")

# --- How many of each digit? ----------------------------------------------
counts = np.bincount(labels, minlength=10)
for digit, n in enumerate(counts):
    print(f"  digit {digit}: {n} images")

# --- Train / test split ---------------------------------------------------
# The network learns from the training set only. The test set is kept back
# so we can measure accuracy on digits it has never seen.
x_train, y_train = images[:N_TRAIN], labels[:N_TRAIN]
x_test, y_test = images[N_TRAIN:], labels[N_TRAIN:]
print(f"train: {len(x_train)} images, test: {len(x_test)} images")

# --- How much of each image is ink? ---------------------------------------
ink = (images > 0).mean() * 100
print(f"on average {ink:.1f}% of pixels have any ink; the rest are exactly 0")

# --- Picture 1: the first 20 images ----------------------------------------
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
fig, axes = plt.subplots(2, 10, figsize=(10, 2.6))
for ax, img, lab in zip(axes.flat, images[:20], labels[:20]):
    ax.imshow(img.reshape(28, 28), cmap="gray_r", vmin=0, vmax=255)
    ax.set_title(str(lab))
    ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "docs", "first_digits.png"), dpi=120)

# --- Picture 2: the average image of each digit ----------------------------
fig, axes = plt.subplots(1, 10, figsize=(10, 1.6))
for digit, ax in enumerate(axes):
    mean_img = images[labels == digit].mean(axis=0)
    ax.imshow(mean_img.reshape(28, 28), cmap="gray_r")
    ax.set_title(str(digit))
    ax.axis("off")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "docs", "average_digits.png"), dpi=120)

print("saved docs/first_digits.png and docs/average_digits.png")
