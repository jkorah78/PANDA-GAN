#!/usr/bin/env python
# coding: utf-8
"""
Generate train/test patches from large TIFFs by splitting each raster by rows.
Top half → training patches, bottom half → test patches.
Grid-based (systematic) sampling only.
"""

import numpy as np
import rasterio
from rasterio.windows import Window
import os
import argparse
from tqdm import tqdm


def check_train_patch_quality(patch, max_invalid_percent, presence_band_index, nodata):
    presence = patch[..., presence_band_index]
    total_pixels = presence.size
    invalid = np.sum(np.isnan(presence))
    invalid += np.sum(presence == 0)
    if nodata is not None:
        invalid += np.sum(presence == nodata)
    return (invalid / total_pixels) * 100 <= max_invalid_percent


def check_test_patch_quality(patch, max_invalid_percent, presence_band_index, nodata):
    presence = patch[..., presence_band_index]
    total_pixels = presence.size
    invalid = np.sum(np.isnan(presence))
    return (invalid / total_pixels) * 100 <= max_invalid_percent


def generate_patches_from_region(src, row_start, row_end, patch_size, stride,
                                 max_invalid_percent, b1_band_index, output_dir,
                                 quality_fn, patch_offset=0):
    """
    Generate grid-based patches from a row slice of an open rasterio dataset.

    Returns (saved, dropped, total_generated)
    """
    os.makedirs(output_dir, exist_ok=True)

    nodata = src.nodata
    width = src.width
    region_height = row_end - row_start

    n_x = (width - patch_size) // stride + 1
    n_y = (region_height - patch_size) // stride + 1
    total = n_x * n_y

    saved = 0
    dropped = 0
    patch_idx = patch_offset

    pbar = tqdm(total=total, desc=f"  rows {row_start}-{row_end}")

    for i in range(n_y):
        for j in range(n_x):
            row = row_start + i * stride
            col = j * stride
            window = Window(col, row, patch_size, patch_size)
            patch = src.read(window=window)       # (C, H, W)
            patch = np.moveaxis(patch, 0, -1)     # (H, W, C)

            if patch.shape[:2] != (patch_size, patch_size):
                pbar.update(1)
                continue

            if quality_fn(patch, max_invalid_percent, b1_band_index, nodata):
                filename = f"patch_{patch_idx:05d}.tif"
                filepath = os.path.join(output_dir, filename)
                patch_out = np.moveaxis(patch, -1, 0)
                profile = src.profile.copy()
                profile.update({
                    'height': patch_size,
                    'width': patch_size,
                    'transform': src.window_transform(window)
                })
                with rasterio.open(filepath, 'w', **profile) as dst:
                    dst.write(patch_out)
                saved += 1
                patch_idx += 1
            else:
                dropped += 1

            pbar.update(1)
            pbar.set_postfix({'saved': saved, 'dropped': dropped})

    pbar.close()
    return saved, dropped


def process_raster(input_tiff, train_dir, test_dir, patch_size, stride,
                   max_invalid_percent, b1_band_index, mode,
                   train_patch_offset=0, test_patch_offset=0):
    """
    Split a single raster by rows (top=train, bottom=test) and generate patches
    for the requested mode.

    Returns (train_saved, train_dropped, test_saved, test_dropped)
    """
    with rasterio.open(input_tiff) as src:
        height = src.height
        split_row = height // 2

        print(f"\nRaster: {input_tiff}")
        print(f"  Size: {src.width} x {height}  |  split row: {split_row}")

        train_saved = train_dropped = 0
        test_saved = test_dropped = 0

        if mode in ('train', 'both'):
            print("  [train] top half")
            train_saved, train_dropped = generate_patches_from_region(
                src, 0, split_row, patch_size, stride,
                max_invalid_percent, b1_band_index, train_dir,
                quality_fn=check_train_patch_quality,
                patch_offset=train_patch_offset
            )

        if mode in ('test', 'both'):
            print("  [test] bottom half")
            test_saved, test_dropped = generate_patches_from_region(
                src, split_row, height, patch_size, stride,
                max_invalid_percent, b1_band_index, test_dir,
                quality_fn=check_test_patch_quality,
                patch_offset=test_patch_offset
            )

    return train_saved, train_dropped, test_saved, test_dropped


def main():
    parser = argparse.ArgumentParser(
        description='Generate train/test patches from TIFFs via row-based split (grid sampling)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train patches only from one raster
  python GeneratePatchesWithSplit.py --mode train -i field.tif --train_dir patches/train

  # Both splits from one raster
  python GeneratePatchesWithSplit.py --mode both -i field.tif --train_dir patches/train --test_dir patches/test

  # Multiple rasters in a directory
  python GeneratePatchesWithSplit.py --mode both --input_dir rasters/ --train_dir patches/train --test_dir patches/test --patch_size 16 --stride 16
        """
    )

    parser.add_argument('--mode', required=True, choices=['train', 'test', 'both'],
                        help='Which split to generate: train (top), test (bottom), or both')

    # Input: single file or directory
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('-i', '--input', type=str,
                             help='Single input TIFF file')
    input_group.add_argument('--input_dir', type=str,
                             help='Directory of TIFF files (processes all *.tif)')

    parser.add_argument('--train_dir', type=str, default='patches/train',
                        help='Output directory for training patches (default: patches/train)')
    parser.add_argument('--test_dir', type=str, default='patches/test',
                        help='Output directory for test patches (default: patches/test)')
    parser.add_argument('--patch_size', type=int, default=4,
                        help='Patch size H=W (default: 4)')
    parser.add_argument('--stride', type=int, default=4,
                        help='Grid stride (default: patch_size, non-overlapping)')
    parser.add_argument('--max_invalid', type=int, default=10,
                        help='Max invalid pixel %% per patch (default: 10)')
    parser.add_argument('--presence', type=int, default=-1,
                        help='Band index used for quality check, -1=last (default: -1)')

    args = parser.parse_args()

    stride = args.stride if args.stride else args.patch_size

    # Collect input files
    if args.input:
        raster_files = [args.input]
    else:
        raster_files = sorted([
            os.path.join(args.input_dir, f)
            for f in os.listdir(args.input_dir)
            if f.lower().endswith('.tif')
        ])
        if not raster_files:
            print(f"No .tif files found in {args.input_dir}")
            return

    print("\n" + "=" * 70)
    print("PATCH GENERATION WITH ROW SPLIT")
    print("=" * 70)
    print(f"Mode:       {args.mode}")
    print(f"Patch size: {args.patch_size}x{args.patch_size}")
    print(f"Stride:     {stride}")
    print(f"Max invalid:{args.max_invalid}%")
    print(f"Rasters:    {len(raster_files)}")
    print("=" * 70)

    total_train_saved = total_train_dropped = 0
    total_test_saved = total_test_dropped = 0

    for raster_path in raster_files:
        tr_s, tr_d, te_s, te_d = process_raster(
            raster_path,
            args.train_dir, args.test_dir,
            args.patch_size, stride,
            args.max_invalid, args.presence,
            args.mode,
            train_patch_offset=total_train_saved,
            test_patch_offset=total_test_saved
        )
        total_train_saved += tr_s
        total_train_dropped += tr_d
        total_test_saved += te_s
        total_test_dropped += te_d

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if args.mode in ('train', 'both'):
        attempts = total_train_saved + total_train_dropped
        pct = total_train_saved / attempts * 100 if attempts else 0
        print(f"Train  saved: {total_train_saved:,}  dropped: {total_train_dropped:,}  ({pct:.1f}% kept)  → {args.train_dir}")
    if args.mode in ('test', 'both'):
        attempts = total_test_saved + total_test_dropped
        pct = total_test_saved / attempts * 100 if attempts else 0
        print(f"Test   saved: {total_test_saved:,}  dropped: {total_test_dropped:,}  ({pct:.1f}% kept)  → {args.test_dir}")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    main()
