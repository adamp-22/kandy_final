"""Shared Phase II utilities: paths, the two models, image edits and Fourier tools.

The analysis steps (Grad-CAM, probes, projections, neighbours) and all plotting stay
in the notebooks so a reader can follow them there.
"""

import csv
import hashlib
import json
import os
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

# Resolve paths from this file so they do not depend on where Jupyter was opened.
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "phase2/data"
SPLIT_DIR = ROOT / "data/baseline_seed1"
MANIFEST_SHA256 = "098210d89f9441376008d520f72aeef5f65a7aa6b5e0073ba4e875c979e1f205"

# Same colours as Phase I: REAL blue, FAKE vermillion (Okabe–Ito).
REAL_COLOR, FAKE_COLOR = "#0072B2", "#D55E00"

# One fixed, balanced cohort of 2,000 validation images (1,000 per label).
COHORT_SEED, PER_CLASS = 20261103, 1000
# Phase I seeded the noise field per validation image with this value.
NOISE_SEED = 2026

# Six conditions: two that hide fakes, two that add detail, and JPEG (mixed effect).
CONDITIONS = [
    dict(key="original", name="Original", family="Original", value=None),
    dict(key="blur", name="Blur 0.6 px", family="Blur", value=0.6),
    dict(key="resize", name="Resize 28 px", family="Resize", value=28),
    dict(key="jpeg", name="JPEG q60", family="JPEG", value=60),
    dict(key="noise", name="Noise σ 0.10", family="Noise", value=0.10),
    dict(key="sharpen", name="Sharpen 200%", family="Sharpen", value=200),
]
# Original is the neutral reference; the five edits use a validated categorical palette.
CONDITION_COLORS = {
    "original": "#3d3d3d", "blur": "#6a4ce2", "resize": "#00b894",
    "jpeg": "#f2a600", "noise": "#ee7fac", "sharpen": "#008a17",
}
CONDITION_MARKERS = {
    "original": "o", "blur": "s", "resize": "D", "jpeg": "^", "noise": "v", "sharpen": "P",
}

MODELS = {
    "cnn": dict(name="CNN", run="baseline_plain_seed1", selected_epoch=19, epochs=24,
                penultimate="hidden (64 units)"),
    "resnet": dict(name="ResNet18", run="resnet18_plain_seed1", selected_epoch=5, epochs=10,
                   penultimate="pooled layer4 (512 units)"),
}


# ----------------------------------------------------------------------------
# Saved data
# ----------------------------------------------------------------------------

def load_npz(path):
    """Read all arrays while the file is open; later cells use them directly."""
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def bundle_path(model):
    return DATA / f"{model}_phase2_bundle.npz"


def cohort_path():
    return DATA / "phase2_cohort.npz"


def save_npz(path, arrays):
    """Write a complete temporary file before replacing an earlier bundle."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def object_from_path(path):
    """CIFAKE names end in '(n)' for object class n+1; names without it are class 0."""
    stem = Path(path).stem
    if stem.endswith(")") and "(" in stem:
        return int(stem[stem.rindex("(") + 1:-1]) - 1
    return 0


def load_split(split):
    """Load the audited local split; refuse a different split than the experiment's."""
    manifest = SPLIT_DIR / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError("Run python phase1/prepare_data.py from the repository root first.")
    if sha256_file(manifest) != MANIFEST_SHA256:
        raise ValueError("The local split differs from the recorded experiment.")
    with manifest.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    images = np.load(SPLIT_DIR / f"{split}_images.npy", mmap_mode="r")
    labels = np.load(SPLIT_DIR / f"{split}_labels.npy")
    assert images.shape == (len(labels), 3, 32, 32)
    assert np.array_equal(labels, [int(row["label"]) for row in rows])
    objects = np.array([object_from_path(row["path"]) for row in rows], dtype=np.int8)
    return images, labels, objects


def cohort_indices(labels, seed=COHORT_SEED, per_class=PER_CLASS):
    """The fixed balanced validation cohort (sorted validation rows)."""
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(np.flatnonzero(labels == label), per_class, replace=False) for label in [0, 1]]
    return np.sort(np.concatenate(chosen)).astype(np.int32)


# ----------------------------------------------------------------------------
# Image edits (identical definitions to Phase I)
# ----------------------------------------------------------------------------

def edit_image(image, condition, image_index):
    """Apply one Phase I edit to a 3×32×32 uint8 image and return the same layout."""
    family, value = condition["family"], condition["value"]
    assert image.dtype == np.uint8 and image.shape == (3, 32, 32)
    if family == "Original":
        return image.copy()
    if family == "Noise":
        # One fixed noise field per validation image, as in Phase I.
        rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, int(image_index)]))
        noise = rng.standard_normal(image.shape, dtype=np.float32)
        changed = np.clip(image.astype(np.float32) / 255 + float(value) * noise, 0, 1)
        return np.rint(changed * 255).astype(np.uint8)
    # Pillow expects the colour channel last.
    source = Image.fromarray(np.ascontiguousarray(image.transpose(1, 2, 0)))
    if family == "Blur":
        changed = source.filter(ImageFilter.GaussianBlur(radius=float(value)))
    elif family == "Resize":
        changed = source.resize((value, value), Image.Resampling.BILINEAR).resize((32, 32), Image.Resampling.BILINEAR)
    elif family == "Sharpen":
        changed = source.filter(ImageFilter.UnsharpMask(radius=1, percent=int(value), threshold=0))
    elif family == "JPEG":
        stream = BytesIO()
        source.save(stream, format="JPEG", quality=int(value), subsampling=0, optimize=False, progressive=False)
        stream.seek(0)
        with Image.open(stream) as decoded:
            changed = decoded.convert("RGB")
    else:
        raise ValueError(f"Unknown edit: {family}")
    return np.asarray(changed, dtype=np.uint8).transpose(2, 0, 1).copy()


def edit_all(images, condition, image_indices):
    return np.stack([edit_image(image, condition, index) for image, index in zip(images, image_indices)])


# ----------------------------------------------------------------------------
# Fourier tools
# ----------------------------------------------------------------------------

def frequency_radius(size=32):
    """Distance of every 2-D frequency from zero, in cycles per image (unshifted FFT layout)."""
    f = np.fft.fftfreq(size) * size
    return np.hypot(*np.meshgrid(f, f, indexing="ij"))


def radial_bins(size=32):
    """Integer ring index for each frequency: ring r holds radii in [r − 0.5, r + 0.5)."""
    return np.rint(frequency_radius(size)).astype(int)


def luminance(images):
    """Weighted RGB sum (ITU-R 601) for N×3×H×W arrays scaled to 0–1."""
    return np.tensordot(np.asarray([0.299, 0.587, 0.114]), images, axes=([0], [1]))


def power_spectra(gray):
    """Per-image power |F|² after removing the mean and applying a Hann window."""
    size = gray.shape[-1]
    window = np.outer(np.hanning(size), np.hanning(size))
    centred = (gray - gray.mean(axis=(-2, -1), keepdims=True)) * window
    return np.abs(np.fft.fft2(centred)) ** 2


def ring_mean(power, bins):
    """Average a power array over each frequency ring (last two axes)."""
    flat = power.reshape(*power.shape[:-2], -1)
    rings = bins.ravel()
    counts = np.bincount(rings)
    sums = np.stack([flat[..., rings == r].sum(-1) for r in range(len(counts))], axis=-1)
    return sums / counts


def ring_share(power, bins):
    """Fraction of each array's total power that falls into each ring."""
    flat = power.reshape(*power.shape[:-2], -1)
    rings = bins.ravel()
    sums = np.stack([flat[..., rings == r].sum(-1) for r in range(rings.max() + 1)], axis=-1)
    return sums / sums.sum(-1, keepdims=True)


def ring_sum(values, bins):
    """Sum an array over each frequency ring (last two axes)."""
    flat = values.reshape(*values.shape[:-2], -1)
    rings = bins.ravel()
    return np.stack([flat[..., rings == r].sum(-1) for r in range(rings.max() + 1)], axis=-1)


def band_filter(images, cutoff, kind):
    """Ideal circular filter per colour channel on 0–1 floats; the mean colour (DC) is always kept.

    kind="low" keeps frequencies with radius <= cutoff; kind="high" removes 0 < radius < cutoff.
    """
    radius = frequency_radius(images.shape[-1])
    keep = radius <= cutoff if kind == "low" else (radius >= cutoff) | (radius == 0)
    spectrum = np.fft.fft2(images, axes=(-2, -1))
    filtered = np.fft.ifft2(spectrum * keep, axes=(-2, -1)).real
    return np.clip(filtered, 0, 1).astype(np.float32)


# ----------------------------------------------------------------------------
# Models (same architectures as the Phase I notebooks)
# ----------------------------------------------------------------------------

def build_model(model):
    import torch
    from torch import nn
    import torch.nn.functional as F
    import torchvision

    if model == "cnn":
        class BaselineCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(
                    nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(32, 32, 3), nn.ReLU(), nn.MaxPool2d(2))
                self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(1152, 64), nn.ReLU(), nn.Linear(64, 1))

            def forward(self, x):
                return self.classifier(self.features(x)).squeeze(1)

            def layers(self, x):
                """Named activations in order, ending with the penultimate vector and the REAL logit."""
                f, c = self.features, self.classifier
                conv1 = f[1](f[0](x))
                conv2 = f[4](f[3](f[2](conv1)))
                hidden = c[2](c[1](c[0](f[5](conv2))))
                return {"conv1": conv1, "conv2": conv2, "hidden": hidden}, c[3](hidden).squeeze(1)

        return BaselineCNN()

    class CifakeResNet18(nn.Module):
        """Native RGB [0,1] -> full-frame 224 resize -> ImageNet normalization -> one REAL logit."""

        def __init__(self):
            super().__init__()
            self.net = torchvision.models.resnet18(weights=None)
            self.net.fc = nn.Linear(self.net.fc.in_features, 1)
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

        def preprocess(self, x):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
            return (x - self.mean) / self.std

        def forward(self, x):
            return self.net(self.preprocess(x)).squeeze(1)

        def layers(self, x):
            b = self.net
            stem = b.relu(b.bn1(b.conv1(self.preprocess(x))))
            layer1 = b.layer1(b.maxpool(stem))
            layer2 = b.layer2(layer1)
            layer3 = b.layer3(layer2)
            layer4 = b.layer4(layer3)
            pooled = b.avgpool(layer4).flatten(1)
            return ({"stem": stem, "layer1": layer1, "layer2": layer2, "layer3": layer3,
                     "layer4": layer4, "pooled": pooled}, b.fc(pooled).squeeze(1))

    return CifakeResNet18()


def checkpoint_path(model, epoch=None):
    run = ROOT / "runs" / MODELS[model]["run"]
    return run / "best.pt" if epoch is None else run / "checkpoints" / f"epoch_{epoch:03d}.pt"


def load_model(model, device, epoch=None):
    """Load the selected weights (epoch=None) or the weights saved after one training epoch."""
    import torch

    state = torch.load(checkpoint_path(model, epoch), map_location="cpu", weights_only=False)
    weights = state["model_state_dict"] if model == "cnn" else state["model"]
    net = build_model(model)
    net.load_state_dict(weights, strict=True)
    return net.to(device).eval()


def pick_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available()
                        else "mps" if torch.backends.mps.is_available() else "cpu")


# ----------------------------------------------------------------------------
# Small numeric and plotting helpers
# ----------------------------------------------------------------------------

def p_fake(logits):
    """Convert REAL logits to a numerically stable probability of FAKE."""
    return np.exp(-np.logaddexp(0, np.asarray(logits, dtype=np.float64)))


def upsample(maps, size=32):
    """Bilinear enlargement of N×h×w maps to N×size×size (display only; adds no detail)."""
    return np.stack([np.asarray(Image.fromarray(m.astype(np.float32), mode="F").resize(
        (size, size), Image.Resampling.BILINEAR)) for m in maps])


def show_plot(name=None):
    """Show the figure in Jupyter; when run as a script, save it so it can be checked."""
    import matplotlib.pyplot as plt

    if "ipykernel" in sys.modules:
        plt.show()
    else:
        folder = Path(os.environ.get("PHASE2_FIGDIR", ROOT / "phase2/_figures"))
        folder.mkdir(parents=True, exist_ok=True)
        figure_id = name or f"figure_{len(list(folder.glob('*.png'))) + 1:02d}"
        plt.savefig(folder / f"{figure_id}.png", dpi=110, bbox_inches="tight")
    plt.close("all")


def spread_labels(ax, x, ys, texts, min_gap=None, **style):
    """Direct labels at the right end of lines, nudged apart so they do not overlap."""
    ys = np.asarray(ys, dtype=float)
    order = np.argsort(ys)
    low, high = ax.get_ylim()
    gap = min_gap if min_gap is not None else 0.045 * (high - low)
    placed = ys[order].copy()
    # Push overlapping labels upwards, then pull the top ones back below the upper edge.
    for k in range(1, len(placed)):
        placed[k] = max(placed[k], placed[k - 1] + gap)
    if len(placed) and placed[-1] > high:
        placed[-1] = high
        for k in range(len(placed) - 2, -1, -1):
            placed[k] = min(placed[k], placed[k + 1] - gap)
    for i, y in zip(order, placed):
        ax.annotate(texts[i], (x, ys[i]), xytext=(x, y), textcoords="data",
                    xycoords="data", fontsize=7, va="center", color="#333333",
                    annotation_clip=False, **style)


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    return "\n".join(lines)


def show_table(headers, rows):
    text = markdown_table(headers, rows)
    if "ipykernel" in sys.modules:
        from IPython.display import Markdown, display
        display(Markdown(text))
    else:
        print(text)
