import traceback
from datetime import datetime

import numpy as np
import cv2
import matplotlib.pyplot as plt
import argparse
import os, sys
import math

from tqdm import tqdm

import model
import dcgan
import load
import time
from tensorflow.keras.models import load_model
import tensorflow as tf
import mlflow
import optuna

mlflow.set_experiment("GASP")

run_name = f"gan_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
mlflow.start_run(run_name=run_name)




def anomaly_detection(raster_files, valid_masks, args, g=None, d=None, out_path="outputs/similar.tif"):

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    print("\n" + "=" * 60)
    print("RUNNING ANOMALY DETECTION")
    print("=" * 60)

    print("Building AnoGAN model...")
    anogan_model = model.anomaly_detector(args, g=g, d=d)

    print(f"Found {len(raster_files)} raster files")

    all_scores = {}

    for i, (patch, mask) in enumerate(zip(raster_files, valid_masks)):
        print(f"\n[{i + 1}/{len(raster_files)}] Processing raster {i}")
        print(f"patch name is : raster_{i}")

        # patch is already (H, W, C) float32 — no need to reload
        x_in = patch.reshape(1, args.imgsize, args.imgsize, args.channels)
        mask = mask.reshape(1, args.imgsize, args.imgsize, 1)

        print(f"  Input patch shape: {x_in.shape}, mask shape: {mask.shape}")

        score, _ = model.compute_anomaly_score(
            args=args,
            model=anogan_model,
            x=x_in,
            mask=mask,
            iterations=2,
            d=d,
            verbose=1,
            use_masking=False
        )

        all_scores[i] = score
        print(f"  Score: {score:.6f}")

    # Rank descending
    ranked = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    n_select = int(len(ranked) * 0.10)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save sorted scores to text file
    with open(f"CornData/Ten_Runs_Results/5/corn_anomaly_scores_ranked_5_{timestamp}.txt", "w") as f:
        f.write("Rank\tIndex\tScore\n")
        f.write("-" * 40 + "\n")
        for rank, (idx, score) in enumerate(ranked, start=1):
            f.write(f"{rank}\t{idx}\t{score:.6f}\n")

    print("Saved ranked scores")

    output_path = f"CornData/Ten_Runs_Results/5/Ablation-corn-top-anomalous_patches_5_{timestamp}.txt"
    with open(output_path, 'w') as f:
        for idx, score in ranked[:n_select]:
            f.write(f"raster_{idx},{score:.6f}\n")

    print(f"\nSelected {n_select} / {len(ranked)} most anomalous patches")
    print(f"Saved to {output_path}")
    print("=" * 60)

    ano_score = ranked[0][1] if ranked else None
    patch_scores = {f"raster_{k}": v for k, v in all_scores.items()}
    original_hwC = None
    similar_hwC = None
    residual = None

    return ano_score, patch_scores, original_hwC, similar_hwC, residual

def analyze_patch_anomalies_detailed(original, generated, patch_scores, discriminator,
                                     output_dir='outputs/detailed_analysis'):
    """
    Perform additional detailed analysis of patch anomalies.
    Optional extended analysis function.
    """
    from patchGan import (
        visualize_patch_scores,
        visualize_patch_components,
        visualize_anomalous_regions,
        compute_patch_anomaly_scores
    )

    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("DETAILED PATCH ANALYSIS")
    print("=" * 60)

    # Re-compute with different weighting schemes
    weight_configs = [
        (0.95, 0.05, "reconstruction_focused"),
        (0.5, 0.5, "balanced"),
        (0.1, 0.9, "discriminator_focused")
    ]

    for alpha, beta, label in weight_configs:
        scores, comps = compute_patch_anomaly_scores(
            original, generated, discriminator,
            alpha=alpha, beta=beta
        )

        visualize_patch_scores(
            scores,
            title=f"Anomaly Scores ({label.replace('_', ' ').title()})",
            save_path=f"{output_dir}/heatmap_{label}.png",
            show=False
        )
        print(f"[saved] Heatmap with {label} weighting")

    # Visualize with different thresholds
    thresholds = [0.5, 0.7, 0.9]
    for thresh in thresholds:
        fig, axes, anom_mask = visualize_anomalous_regions(
            original,
            patch_scores,
            threshold=thresh,
            save_path=f"{output_dir}/overlay_thresh_{thresh:.1f}.png",
            show=False
        )
        n_anomalies = anom_mask.sum()
        print(f"[saved] Overlay with threshold={thresh:.1f} ({n_anomalies} anomalous pixels)")

    print("=" * 60 + "\n")


def run(args):
    """
    Main execution function.
    """
    print("\n" + "=" * 70)
    print(f"Mode: {args.mode}")
    print(f"Image size: {args.imgsize}x{args.imgsize}")
    print(f"Channels: {args.channels}")
    print(f"Latent dims: {args.zdims}")
    print("=" * 70 + "\n")

    # ===== LOAD DATA =====
    print("Loading data...")
    raster_files, valid_masks = load.load_raster_data(args.datapath, args.backgroundpath, args.imgsize,
                                                      args.mode)
    # ===== INITIALIZE DCGAN/PATCHGAN =====
    print("\nInitializing GAN model...")
    DCGAN = dcgan.DCGAN(args)

    # ===== TRAINING =====
    if args.mode == 'train':

        print("\n" + "=" * 60)
        print("TRAINING PATCHGAN")
        print("=" * 60)

        # Validate data
        if raster_files is None or len(raster_files) == 0:
            raise ValueError("No training data loaded! Check your datapath.")

        # Train using the full training loop
        # NOTE: dcgan.py needs a train_full() wrapper or we need to call train() in a loop
        # For now, we'll implement the loop here

        n_samples = raster_files.shape[0]
        steps_per_epoch = max(1, n_samples // args.batchsize)

        print(f"Training samples: {n_samples}")
        print(f"Batch size: {args.batchsize}")
        print(f"Steps per epoch: {steps_per_epoch}")
        print(f"Epochs: {args.epoch}")
        print(f"Total training steps: {args.epoch * steps_per_epoch}\n")

        d_losses, g_losses = [], []

        np.random.seed(args.seed)
        tf.random.set_seed(args.seed)

        for epoch in range(args.epoch):
            print(f"\nEpoch {epoch + 1}/{args.epoch}")

            # Shuffle data
            np.random.seed(args.seed + epoch)
            indices = np.random.permutation(n_samples)
            X_shuffled = raster_files[indices]

            masks_shuffled = valid_masks[indices]

            epoch_d_losses, epoch_g_losses = [], []

            # Progress bar for this epoch
            pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch + 1}")

            for step in pbar:
                batch_start = step * args.batchsize
                batch_end = min(batch_start + args.batchsize, n_samples)

                if batch_end - batch_start < args.batchsize // 2:
                    # Skip incomplete batches at end
                    continue

                x_batch = X_shuffled[batch_start:batch_end]
                mask_batch = masks_shuffled[batch_start:batch_end]
                # Call training step (single batch)
                d_loss, g_loss = DCGAN.train(x_batch, mask_batch, l1_weight=0.5, g_steps=args.g_steps, use_masking=True)

                # # global_step = epoch * len(dataloader) + epoch

                epoch_d_losses.append(float(d_loss))
                epoch_g_losses.append(float(g_loss))

                # Update progress bar
                pbar.set_postfix({
                    'D': f'{d_loss:.4f}',
                    'G': f'{g_loss:.4f}'
                })

            # Epoch summary
            avg_d = np.mean(epoch_d_losses)
            avg_g = np.mean(epoch_g_losses)
            d_losses.extend(epoch_d_losses)
            g_losses.extend(epoch_g_losses)
            mlflow.log_metric("g_loss", avg_g, step=epoch)
            mlflow.log_metric("d_loss", avg_d, step=epoch)

            print(f"Epoch {epoch + 1} complete - Avg D: {avg_d:.4f}, Avg G: {avg_g:.4f}")



        # Final save
        print("\nTraining complete! Saving final models...")
        # os.makedirs('CornData/savedModels/', exist_ok=True)
        DCGAN.g.save(f'CornData/Ten_Saved_Models/10/generator_{datetime.now().strftime("%Y%m%d_%H%M%S")}.h5')
        DCGAN.d.save(f'CornData/Ten_Saved_Models/10/discriminator_{datetime.now().strftime("%Y%m%d_%H%M%S")}.h5')

        # Plot training losses
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(d_losses, label='Discriminator', alpha=0.7)
        plt.xlabel('Training Step')
        plt.ylabel('Loss')
        plt.title('Discriminator Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(g_losses, label='Generator', alpha=0.7, color='orange')
        plt.xlabel('Training Step')
        plt.ylabel('Loss')
        plt.title('Generator Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'./result/training_losses_{int(time.time())}.png', dpi=150)
        print(f"[saved] Training loss plot -> ./result/training_losses.png")
        plt.close()

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE!")
        print("=" * 60)
        # return float(tf.reduce_mean(g_losses))
        return float(tf.reduce_mean(g_losses[-steps_per_epoch:]))

    # ===== TESTING / ANOMALY DETECTION =====
    if args.mode == 'test':


        # Run anomaly detection with patch-level scoring
        g = load_model('CornData/Ten_Saved_Models/5/generator_20261026_205044.h5',
                       custom_objects={'mse': tf.keras.losses.MeanSquaredError()})
        d = load_model('CornData/Ten_Saved_Models/5/discriminator_20261026_205044.h5',
                       custom_objects={'mse': tf.keras.losses.MeanSquaredError()})
        score, patch_scores, query, pred, diff = anomaly_detection(raster_files, valid_masks, args, g=g, d=d)

        # Standard visualization (from Playground.py)
        print("\nGenerating standard visualizations...")
        # Playground.illustrate(query, pred, diff, base="outputs/")

        # Optional: Extended detailed analysis
        if args.detailed_analysis:
            analyze_patch_anomalies_detailed(
                query, pred, patch_scores, DCGAN.d,
                output_dir='outputs/detailed_analysis'
            )

    print("\n" + "=" * 70)
    print(" EXECUTION COMPLETE")
    print("=" * 70 + "\n")


def validate_args(args):
    """Validate arguments."""
    if args.imgsize % 4 != 0:
        raise ValueError(
            f"imgsize must be divisible by 4 for the current generator architecture. "
            f"Got {args.imgsize}. Try: 4, 8, 12, 16, 20, 24, 28, 32, etc."
        )
    if args.channels < 1:
        raise ValueError(f"channels must be positive, got {args.channels}")

    if args.mode not in ('train', 'score'):
        raise ValueError(f"mode must be 'train' or 'score', got {args.mode}")

    if args.mode == 'train' and not args.datapath:
        raise ValueError("--datapath is required for train mode")

    if args.mode == 'score' and not args.backgroundpath:
        raise ValueError("--backgroundpath is required for score mode")

    if args.epoch < 1:
        raise ValueError(f"epoch must be positive, got {args.epoch}")
    if args.batchsize < 1:
        raise ValueError(f"batchsize must be positive, got {args.batchsize}")


def build_args(argv=None):
    parser = argparse.ArgumentParser(
        description='GASP: GAN and Anomaly-based Sampling for generating Pseudo-absences in crop suitability modeling',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train --datapath train_patches/ --epoch 100 --batchsize 64
  python main.py --mode score --backgroundpath background_patches/ --imgsize 4 --channels 19
        """
    )

    # Data paths
    parser.add_argument('--datapath', '-d', type=str,
                        help='Path to training data directory (contains .tif patches)')
    parser.add_argument('--backgroundpath', '-p', type=str,
                        help='Path to background patches to score (contains .tif patches)')

    # Training parameters
    parser.add_argument('--mode', '-m', type=str, default='train',
                        choices=['train', 'score'],
                        help='Mode: train or score (default: train)')
    parser.add_argument('--epoch', '-e', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--batchsize', '-b', type=int, default=64,
                        help='Batch size for training (default: %(default)s)')
    parser.add_argument('--lrg', type=float, default=1.3101360595981538e-05,
                        help='Generator learning rate (default: %(default)s)')
    parser.add_argument('--lrd', type=float, default=1.7980105256636605e-07,
                        help='Discriminator learning rate (default: %(default)s)')
    parser.add_argument('--g_steps', type=int, default=6,
                        help='Generator steps per discriminator step (default: 6)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    # Model architecture
    parser.add_argument('--imgsize', type=int, default=4,
                        help='Image size H=W, must be divisible by 4 (default: 4)')
    parser.add_argument('--channels', type=int, default=19,
                        help='Number of image channels (default: 19)')
    parser.add_argument('--zdims', type=int, default=50,
                        help='Latent space dimensions (default: 50)')

    # Analysis options
    parser.add_argument('--detailed_analysis', action='store_true',
                        help='Run extended analysis with multiple visualizations')

    # Legacy parameters (kept for compatibility)
    parser.add_argument('--img_idx', type=int, default=14,
                        help='(legacy, not used)')
    parser.add_argument('--label_idx', type=int, default=1,
                        help='(legacy, not used)')

    return parser.parse_args(argv)

def main(args):
    mlflow.end_run()
    with mlflow.start_run(run_name=f"run_{datetime.now().strftime('%H%M')}"):
        mlflow.log_params({
            "lrg": args.lrg,
            "lrd": args.lrd,
            "batch_size": args.batchsize,
            "g_steps": args.g_steps,
            "z_dim": args.zdims,
        })

    try:
        validate_args(args)
    except ValueError as e:
        print(f"\nERROR: {e}\n")
        raise ValueError(f"validate_args failed: {e}")

    try:
        return run(args)
    except Exception as e:
        print(f"\nERROR during execution: {e}")
        traceback.print_exc()
        sys.exit(1)


def objective(trial):
    args = build_args([])
    vars(args).update(
        mode="train",
        epoch=100,
        datapath="Path-To-Your-Data",
        lrg=trial.suggest_float("lrg", 1e-6, 1e-4, log=True),
        lrd=trial.suggest_float("lrd", 1e-7, 1e-5, log=True),
        batchsize=trial.suggest_categorical("batch_size", [16, 32, 64]),
        g_steps=trial.suggest_int("g_steps", 4, 8),
        zdims=trial.suggest_categorical("z_dim", [50, 100]),
    )
    return main(args)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        mlflow.set_experiment("GAN_single_run")
        main(build_args())
    else:
        mlflow.set_experiment(f"GASP_optuna/{datetime.now().strftime('%Y%m%d_%H%M')}")
        study = optuna.create_study(direction="minimize")
        try:
            study.optimize(objective, n_trials=50, catch=(Exception,))
        except Exception:
            traceback.print_exc()

        if study.best_trials:
            print("Best trial:")
            print(f"  Value: {study.best_trial.value}")
            print(f"  Params: {study.best_trial.params}")
        else:
            print("No trials completed successfully")
