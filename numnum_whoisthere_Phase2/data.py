"""Dataset loading, exploration, cleaning and preprocessing (MNIST handwritten digits)."""
import gzip
import hashlib
import os
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np

import config

SOURCE = ("MNIST database of handwritten digits (Y. LeCun, C. Cortes, C. J. C. Burges), "
          "OpenML dataset 'mnist_784', https://www.openml.org/d/554")

MNIST_FILES = {
    "train-images-idx3-ubyte": ("f68b3c2dcbeaaa9fbdd348bbdeb94873", 9912422),
    "train-labels-idx1-ubyte": ("d53e105ee54ea40749a09fcbcd1e9432", 28881),
    "t10k-images-idx3-ubyte":  ("9fb629c4189551a2d022fa330f9573f3", 1648877),
    "t10k-labels-idx1-ubyte":  ("ec29112dd5afa0611ce80d1b7f02629c", 4542),
}

MNIST_MIRRORS = (
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://raw.githubusercontent.com/fgnt/mnist/master/",
)


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_idx(folder, name):
    """Reads one MNIST IDX file, gzipped or not."""
    path = folder / name
    opener = open
    if not path.exists():
        path, opener = folder / f"{name}.gz", gzip.open
    with opener(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    shape = struct.unpack(">" + "I" * ndim, data[4 : 4 + 4 * ndim])
    return np.frombuffer(data, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def _is_valid_idx_file(folder, name):
    """True if raw IDX file is structurally valid or .gz file matches its official MD5."""
    raw = folder / name
    if raw.exists() and raw.stat().st_size > 8:
        try:
            with open(raw, "rb") as f:
                header = f.read(4)
                if len(header) == 4 and header[0] == 0 and header[1] == 0 and header[2] == 8:
                    ndim = header[3]
                    dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
                    expected = 4 + 4 * ndim + int(np.prod(dims))
                    if raw.stat().st_size == expected:
                        return True
        except OSError:
            pass
    gz = folder / f"{name}.gz"
    expected_md5, expected_size = MNIST_FILES[name]
    return gz.exists() and gz.stat().st_size == expected_size and _md5(gz) == expected_md5


def _has_idx_files(folder):
    """True when all four MNIST IDX files (valid raw or MD5-verified .gz) are present."""
    return all(_is_valid_idx_file(folder, name) for name in MNIST_FILES)


def _download_one(url, tmp, expected_md5, expected_size, retries=5):
    """Downloads a single .gz file with HTTP Range resume and MD5 verification."""
    for attempt in range(1, retries + 1):
        try:
            downloaded = tmp.stat().st_size if tmp.exists() else 0
            if downloaded > expected_size:
                tmp.unlink()
                downloaded = 0

            headers = {"User-Agent": "Mozilla/5.0"}
            if downloaded > 0:
                headers["Range"] = f"bytes={downloaded}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = getattr(resp, "status", 200)
                if downloaded > 0 and status != 206:
                    downloaded = 0
                mode = "ab" if downloaded > 0 and status == 206 else "wb"
                with open(tmp, mode) as out:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)

            if tmp.stat().st_size == expected_size and _md5(tmp) == expected_md5:
                return
            if tmp.stat().st_size < expected_size:
                print(f"  Interrupted at {tmp.stat().st_size}/{expected_size} bytes "
                      f"(attempt {attempt}/{retries}), resuming...")
                time.sleep(min(2 * attempt, 5))
                continue
            tmp.unlink(missing_ok=True)
            print(f"  Checksum mismatch (attempt {attempt}/{retries}), retrying...")
            time.sleep(min(2 * attempt, 5))
        except Exception as exc:
            print(f"  Download error ({exc}) on attempt {attempt}/{retries}, retrying...")
            time.sleep(min(2 * attempt, 5))

    raise RuntimeError(f"Failed to verify {url} after {retries} attempts")


def _download_idx_files(folder):
    """Downloads any missing or corrupted MNIST .gz files into folder with MD5 verification."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (expected_md5, expected_size) in MNIST_FILES.items():
        if _is_valid_idx_file(folder, name):
            continue
        dest = folder / f"{name}.gz"
        if dest.exists():
            print(f"Removing incomplete/corrupted {dest.name}...")
            dest.unlink()
        tmp = folder / f"{name}.gz.part"
        last_err = None
        for mirror in MNIST_MIRRORS:
            url = f"{mirror}{name}.gz"
            try:
                print(f"Downloading {name}.gz from {mirror}...")
                _download_one(url, tmp, expected_md5, expected_size)
                tmp.replace(dest)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                tmp.unlink(missing_ok=True)
        if last_err is not None:
            raise RuntimeError(f"Failed to download {name}.gz from all mirrors") from last_err


def _load_idx_dir(folder):
    Xtr = _read_idx(folder, "train-images-idx3-ubyte").reshape(-1, 784).astype(np.float32)
    ytr = _read_idx(folder, "train-labels-idx1-ubyte").astype(int)
    Xte = _read_idx(folder, "t10k-images-idx3-ubyte").reshape(-1, 784).astype(np.float32)
    yte = _read_idx(folder, "t10k-labels-idx1-ubyte").astype(int)
    return Xtr, ytr, Xte, yte


def load_mnist():
    """Raw data as float32 pixels in 0-255: X_train, y_train, X_test, y_test, how it was loaded.

    Uses the standard split: first 60,000 images for training, last 10,000 for testing.
    Checks MNIST_LOCAL_DIR (or the project's data/mnist folder) first; if any file is
    missing or corrupted, automatically downloads (with resume and MD5 verification)
    and continues.
    """
    local = os.environ.get("MNIST_LOCAL_DIR")
    target_dir = Path(local) if local else config.DATA_DIR

    if _has_idx_files(target_dir):
        Xtr, ytr, Xte, yte = _load_idx_dir(target_dir)
        return Xtr, ytr, Xte, yte, "the four original MNIST IDX files in a local folder"

    try:
        print(f"MNIST dataset not found or incomplete in {target_dir}. Auto-downloading...")
        _download_idx_files(target_dir)
        Xtr, ytr, Xte, yte = _load_idx_dir(target_dir)
        return Xtr, ytr, Xte, yte, "auto-downloaded original MNIST IDX files"
    except Exception as exc:
        print(f"Direct MNIST mirror download failed ({exc}); falling back to OpenML...")

    from sklearn.datasets import fetch_openml

    print("Downloading MNIST from OpenML...")
    X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)
    X, y = X.astype(np.float32), y.astype(int)
    return X[:60000], y[:60000], X[60000:], y[60000:], "downloaded from OpenML with scikit-learn"


def _row_keys(X):
    """One comparable value per image, so identical images can be found quickly."""
    X = np.ascontiguousarray(X)
    return X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()


def _quality(X, y):
    """Data quality checks for one split."""
    keys = _row_keys(X)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    labels_per_image = {}
    for group, label in zip(inverse.ravel(), y):
        labels_per_image.setdefault(group, set()).add(label)
    return {
        "rows": len(X),
        "missing_values": int(np.isnan(X).sum()),
        "duplicate_images": int(len(X) - len(first)),
        "conflicting_images": int(sum(len(s) > 1 for s in labels_per_image.values())),
        "blank_images": int((np.nan_to_num(X).max(axis=1) == 0).sum()),
        "invalid_labels": int((~np.isin(y, np.arange(10))).sum()),
        "out_of_range_pixels": int(((X < 0) | (X > 255)).sum()),
    }


def explore(X_train, y_train, X_test, y_test):
    """Describes the raw data and its quality problems."""
    shared = np.isin(_row_keys(X_train), _row_keys(X_test)).sum()
    constant = int((X_train.max(axis=0) == X_train.min(axis=0)).sum())
    return {
        "n_features": int(X_train.shape[1]),
        "pixel_min": float(np.nanmin(X_train)),
        "pixel_max": float(np.nanmax(X_train)),
        "zero_share": float((X_train == 0).mean()),
        "constant_pixels": constant,
        "train": _quality(X_train, y_train),
        "test": _quality(X_test, y_test),
        "train_images_also_in_test": int(shared),
    }


def _usable_rows(X, y):
    """True for rows without missing pixels, with a valid label, not blank, first copy only."""
    keys = _row_keys(X)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    # identical images with different labels cannot be trusted: drop every copy
    lowest = np.full(len(first), 10**6)
    highest = np.full(len(first), -(10**6))
    np.minimum.at(lowest, inverse, y)
    np.maximum.at(highest, inverse, y)
    keep = np.zeros(len(X), bool)
    keep[first] = True
    keep &= (lowest == highest)[inverse]
    keep &= ~np.isnan(X).any(axis=1)
    keep &= np.isin(y, np.arange(10))
    keep &= np.nan_to_num(X).max(axis=1) > 0
    return keep


def clean(X_train, y_train, X_test, y_test):
    """Removes unusable rows, and training images that also appear in the test set."""
    keep_train = _usable_rows(X_train, y_train) & ~np.isin(_row_keys(X_train), _row_keys(X_test))
    keep_test = _usable_rows(X_test, y_test)
    removed = {"train": int((~keep_train).sum()), "test": int((~keep_test).sum())}
    return X_train[keep_train], y_train[keep_train], X_test[keep_test], y_test[keep_test], removed


def preprocess(X):
    """Scales pixels from 0-255 to 0-1.

    The divisor is a fixed constant, not learned from the data, so it cannot leak information.
    Steps that do learn from data (constant-pixel removal, PCA, SMOTE) live inside each model's
    pipeline and are refitted on the training part of every fold.
    """
    return (X / 255.0).astype(np.float32)


def class_counts(y):
    return np.bincount(y, minlength=10).astype(int).tolist()


def normalize_pixel_input(X):
    """Safely normalizes raw (0-255) or already-scaled (0-1) pixel arrays to float32 in [0, 1]."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if np.isnan(arr).any():
        arr = np.nan_to_num(arr, nan=0.0)
    if arr.size > 0 and float(arr.max()) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def prepare_unsupervised_data(n_samples=None, pca_components=None, seed=None):
    """Phase 2 unsupervised data preparation on MNIST features ONLY.

    Strictly excludes the target/class column before any cleaning, sampling,
    scaling, dimensionality reduction, or clustering.
    """
    from sklearn.decomposition import PCA
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.preprocessing import MinMaxScaler

    n_samples = n_samples or config.PHASE2_N_SAMPLES
    pca_components = pca_components or config.PHASE2_PCA_COMPONENTS
    seed = config.SEED if seed is None else seed

    X_train_raw, _ignored_y_train, _ignored_X_test, _ignored_y_test, loaded_from = load_mnist()
    # Explicitly drop target labels immediately so they can never influence Phase 2
    del _ignored_y_train, _ignored_X_test, _ignored_y_test

    n_raw = int(len(X_train_raw))
    n_features_raw = int(X_train_raw.shape[1])
    missing_values = int(np.isnan(X_train_raw).sum())
    blank_images = int((np.nan_to_num(X_train_raw).max(axis=1) == 0).sum())
    out_of_range = int(((X_train_raw < 0) | (X_train_raw > 255)).sum())
    zero_share = float((X_train_raw == 0).mean())

    keys = _row_keys(X_train_raw)
    _, first_idx = np.unique(keys, return_index=True)
    duplicate_images = int(n_raw - len(first_idx))

    # Unsupervised cleaning (features only)
    keep = np.zeros(n_raw, dtype=bool)
    keep[first_idx] = True
    keep &= ~np.isnan(X_train_raw).any(axis=1)
    keep &= np.nan_to_num(X_train_raw).max(axis=1) > 0
    X_clean = np.clip(X_train_raw[keep], 0.0, 255.0).astype(np.float32)
    removed_rows = int(n_raw - len(X_clean))

    # Reproducible unlabeled subset so K-Means and Agglomerative are compared on identical records
    rng = np.random.RandomState(seed)
    sample_size = min(int(n_samples), len(X_clean))
    sample_idx = rng.permutation(len(X_clean))[:sample_size]
    X_original = X_clean[sample_idx].copy()

    # Step 1: Pixel range normalization [0, 255] -> [0, 1]
    X_norm = (X_original / 255.0).astype(np.float32)

    # Step 2: Remove constant (zero-variance) border pixels
    vt = VarianceThreshold(threshold=0.0)
    X_active = vt.fit_transform(X_norm)
    constant_pixels = int(n_features_raw - X_active.shape[1])

    # Step 3: Min-Max feature scaling to [0, 1] (preserves sparse border sparsity without amplifying edge noise)
    scaler = MinMaxScaler()
    X_std = scaler.fit_transform(X_active).astype(np.float32)

    # Step 4: PCA dimensionality reduction for noise reduction & Euclidean distance stability
    pca = PCA(n_components=pca_components, random_state=seed)
    X_scaled = pca.fit_transform(X_std).astype(np.float32)
    variance_retained = float(pca.explained_variance_ratio_.sum())

    # 2D PCA projection purely for visualization
    pca_2d = PCA(n_components=2, random_state=seed)
    X_2d = pca_2d.fit_transform(X_scaled).astype(np.float32)
    variance_2d = float(pca_2d.explained_variance_ratio_.sum())

    return {
        "source": SOURCE,
        "loaded_from": loaded_from,
        "X_original": X_original,
        "X_norm": X_norm,
        "X_scaled": X_scaled,
        "X_2d": X_2d,
        "variance_threshold": vt,
        "scaler": scaler,
        "pca": pca,
        "pca_2d": pca_2d,
        "quality": {
            "raw_rows": n_raw,
            "cleaned_rows": int(len(X_clean)),
            "removed_rows": removed_rows,
            "clustering_rows": sample_size,
            "n_features_raw": n_features_raw,
            "active_features": int(X_active.shape[1]),
            "constant_pixels": constant_pixels,
            "missing_values": missing_values,
            "duplicate_images": duplicate_images,
            "blank_images": blank_images,
            "out_of_range_pixels": out_of_range,
            "zero_share": zero_share,
            "pca_components": int(pca_components),
            "pca_variance_retained": variance_retained,
            "pca_2d_variance": variance_2d,
            "target_excluded": True,
        },
    }


def transform_unsupervised(X_raw_or_norm, variance_threshold, scaler, pca):
    """Applies the exact fitted Phase 2 preprocessing pipeline to new unlabeled records."""
    X_norm = normalize_pixel_input(X_raw_or_norm)
    X_active = variance_threshold.transform(X_norm)
    X_std = scaler.transform(X_active)
    return pca.transform(X_std).astype(np.float32)
