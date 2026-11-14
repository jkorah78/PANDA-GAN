# coding:utf-8

import numpy as np
import os
import glob

try:
    from keras.preprocessing.image import load_img, img_to_array
except ImportError:
    from tensorflow.keras.preprocessing.image import load_img, img_to_array

import rasterio
from rasterio.errors import RasterioIOError


# ======================================================================
# RASTER DATA LOADING (MAIN FUNCTION)
# ======================================================================

def load_raster_data(dataset_path=None, background_path=None, img_size=4, mode="train",
                     expect_channels=None, skip_mismatch=True,
                     scale_mode="zscore", max_samples=None):
    """
    Load multi-band .tif patches. The last band is the mask; the rest are features.

    Returns:
        raster_files: (N, H, W, C) normalized features
        masks: (N, H, W) float32 mask
            train: last band with NaN -> 0
            score: 1 where last band is not NaN
    """
    print(f"\n{'=' * 60}\nLOADING RASTER DATA\n{'=' * 60}")
    print(f"Mode: {mode} | Expected size: {img_size}x{img_size} | Scale mode: {scale_mode}")

    folder = dataset_path if mode == 'train' else background_path
    if not folder or not os.path.exists(folder):
        raise FileNotFoundError(f"Patch folder not found: {folder}")

    files = sorted(glob.glob(os.path.join(folder, "*.tif")))
    if not files:
        raise ValueError(f"No .tif files found in {folder}")
    print(f"Found {len(files)} .tif files")

    if max_samples is not None:
        files = files[:max_samples]
        print(f"Limited to {max_samples} samples")

    raster_files, masks = [], []
    skipped = errors = 0

    for fp in files:
        try:
            with rasterio.open(fp) as src:
                arr = np.moveaxis(src.read(), 0, -1)  # (C, H, W) -> (H, W, C)

            H, W, C = arr.shape
            if expect_channels is None:
                expect_channels = C
                print(f"Inferred {expect_channels} channels from first file")

            if skip_mismatch and (H != img_size or W != img_size or C != expect_channels):
                skipped += 1
                continue

            mask_band = arr[:, :, -1]
            raster_files.append(arr[:, :, :-1].astype(np.float32))
            if mode == 'train':
                masks.append(np.nan_to_num(mask_band, nan=0.0).astype(np.float32))
            else:
                masks.append((~np.isnan(mask_band)).astype(np.float32))

        except RasterioIOError as e:
            errors += 1
            print(f"  Error reading {os.path.basename(fp)}: {e}")
        except Exception as e:
            errors += 1
            print(f"  Unexpected error with {os.path.basename(fp)}: {e}")

    print(f"\nLoaded: {len(raster_files)} | Skipped (size/channel mismatch): {skipped} | Errors: {errors}")

    if not raster_files:
        raise ValueError(
            f"No usable patches found.\n"
            f"  Expected: {img_size}x{img_size}x{expect_channels}\n"
            f"  Skipped: {skipped}, Errors: {errors}"
        )

    raster_files = np.stack(raster_files, axis=0)  # (N, H, W, C)
    masks = np.stack(masks, axis=0)                # (N, H, W)
    print(f"Raster shape: {raster_files.shape}")

    raster_files = normalize_rasters(raster_files, mode, scale_mode)
    return raster_files, masks


def normalize_rasters(raster_files, mode, scale_mode="zscore"):
    """Normalize (N, H, W, C) patches. Fit stats in train mode, load them otherwise."""
    print(f"\nNormalizing with '{scale_mode}' method...")

    if scale_mode == "minus1_1":
        raster_files = (raster_files - 127.5) / 127.5

    elif scale_mode == "zscore":
        if mode == "train":
            mean = np.nanmean(raster_files, axis=(0, 1, 2), keepdims=True)
            std = np.nanstd(raster_files, axis=(0, 1, 2), keepdims=True) + 1e-7
            np.save("train_mean.npy", mean)
            np.save("train_std.npy", std)
            print("  Saved train_mean.npy and train_std.npy")
        else:
            mean = np.load("train_mean.npy")
            std = np.load("train_std.npy")
            print("  Loaded train_mean.npy and train_std.npy")
        raster_files = (raster_files - mean) / std
        print(f"  Per-channel mean: min={mean.min():.3f}, max={mean.max():.3f}")
        print(f"  Per-channel std: min={std.min():.3f}, max={std.max():.3f}")

    elif scale_mode == "minmax":
        if mode == "train":
            min_val = np.nanmin(raster_files, axis=(0, 1, 2), keepdims=True)
            max_val = np.nanmax(raster_files, axis=(0, 1, 2), keepdims=True)
            np.save("train_min.npy", min_val)
            np.save("train_max.npy", max_val)
            print("  Saved train_min.npy and train_max.npy")
        else:
            min_val = np.load("train_min.npy")
            max_val = np.load("train_max.npy")
            print("  Loaded train_min.npy and train_max.npy")
        raster_files = 2 * (raster_files - min_val) / (max_val - min_val + 1e-7) - 1

    elif scale_mode == "none":
        print("  No normalization applied")
    else:
        print(f"  Warning: Unknown scale_mode '{scale_mode}', no normalization applied")

    if scale_mode != "none":
        print(f"  Range after normalization: "
              f"[{np.nanmin(raster_files):.3f}, {np.nanmax(raster_files):.3f}]")

    return np.nan_to_num(raster_files, nan=0.0, posinf=0.0, neginf=0.0)

