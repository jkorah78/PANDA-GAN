import traceback
from datetime import datetime
import numpy as np
import cv2
import argparse
import os, sys
from tqdm import tqdm
import model
import dcgan
import load
from tensorflow.keras.models import load_model
import tensorflow as tf
import mlflow
import optuna

mlflow.set_experiment("PANDA_GAN")

run_name = f"PANDA_GAN_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
mlflow.start_run(run_name=run_name)




def anomaly_detection(raster_files, valid_masks, args, g=None, d=None):

    print("\n" + "=" * 60)
    print("RUNNING ANOMALY DETECTION")
    print("=" * 60)

    print("Building the model...")
    detector_model = model.anomaly_detector(args, g=g, d=d)

    print(f"Found {len(raster_files)} raster files")

    all_scores = {}

    for i, (patch, mask) in enumerate(zip(raster_files, valid_masks)):
        print(f"\n[{i + 1}/{len(raster_files)}] Processing raster {i}")

        # patch is already (H, W, C) float32 — no need to reload
        x_in = patch.reshape(1, args.imgsize, args.imgsize, args.channels)
        mask = mask.reshape(1, args.imgsize, args.imgsize, 1)

        print(f"  Input patch shape: {x_in.shape}, mask shape: {mask.shape}")

        score, _ = model.compute_anomaly_score(
            args=args,
            model=detector_model,
            x=x_in,
            mask=mask,
            iterations=50,
            d=d,
            verbose=1
        )

        all_scores[i] = score
        print(f"  Score: {score:.6f}")

    # Rank descending
    ranked = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    n_select = int(len(ranked) * 0.10)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save sorted scores to text file
    with open(f"anomaly_scores_ranked_{timestamp}.txt", "w") as f:
        f.write("Rank\tIndex\tScore\n")
        f.write("-" * 40 + "\n")
        for rank, (idx, sc) in enumerate(ranked, start=1):
            f.write(f"{rank}\t{idx}\t{sc:.6f}\n")

    print("Saved ranked scores")

    output_path = f"top-anomalous_patches_{timestamp}.txt"
    with open(output_path, 'w') as f:
        for idx, sc in ranked[:n_select]:
            f.write(f"raster_{idx},{sc:.6f}\n")

    print(f"\nSelected {n_select} / {len(ranked)} most anomalous patches")
    print(f"Saved to {output_path}")
    print("=" * 60)


def run(args):
    """Load data and dispatch to train or score."""
    print("\n" + "=" * 70)
    print(f"Mode: {args.mode}")
    print(f"Image size: {args.imgsize}x{args.imgsize}")
    print(f"Channels: {args.channels}")
    print(f"Latent dims: {args.zdims}")
    print("=" * 70 + "\n")

    print("Loading data...")
    raster_files, valid_masks = load.load_raster_data(
        args.datapath, args.backgroundpath, args.imgsize, args.mode)

    if args.mode == 'train':
        train(args, raster_files, valid_masks)

    score(args, raster_files, valid_masks)
    print("\n" + "=" * 70)
    print(" EXECUTION COMPLETE")
    print("=" * 70 + "\n")


def train(args, raster_files, valid_masks):
    print("\nInitializing GAN model...")
    gan = dcgan.DCGAN(args)

    print("\n" + "=" * 60)
    print("TRAINING STARTED")
    print("=" * 60)

    n_samples = raster_files.shape[0]
    steps_per_epoch = max(1, n_samples // args.batchsize)
    print(f"Training samples: {n_samples}")
    print(f"Batch size: {args.batchsize}")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Epochs: {args.epoch}")
    print(f"Total training steps: {args.epoch * steps_per_epoch}\n")

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    for epoch in range(args.epoch):
        print(f"\nEpoch {epoch + 1}/{args.epoch}")

        np.random.seed(args.seed + epoch)
        indices = np.random.permutation(n_samples)
        X_shuffled = raster_files[indices]
        masks_shuffled = valid_masks[indices]

        epoch_d, epoch_g = [], []
        pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch + 1}")

        for step in pbar:
            start = step * args.batchsize
            end = min(start + args.batchsize, n_samples)

            d_loss, g_loss = gan.train(X_shuffled[start:end], masks_shuffled[start:end],
                                       g_steps=args.g_steps)
            epoch_d.append(float(d_loss))
            epoch_g.append(float(g_loss))
            pbar.set_postfix({'D': f'{d_loss:.4f}', 'G': f'{g_loss:.4f}'})

        avg_d, avg_g = np.mean(epoch_d), np.mean(epoch_g)
        mlflow.log_metric("g_loss", avg_g, step=epoch)
        mlflow.log_metric("d_loss", avg_d, step=epoch)
        print(f"Epoch {epoch + 1} complete - Avg D: {avg_d:.4f}, Avg G: {avg_g:.4f}")

    print("\nTraining complete! Saving final models...")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    gan.g.save(f'/path/generator_{stamp}.h5')
    gan.d.save(f'path/discriminator_{stamp}.h5')

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)


def score(args, raster_files, valid_masks):
    g = load_model('path/to/your/saved/generator.h5',
                   custom_objects={'mse': tf.keras.losses.MeanSquaredError()})
    d = load_model('path/to/your/saved/discriminator.h5',
                   custom_objects={'mse': tf.keras.losses.MeanSquaredError()})
    anomaly_detection(raster_files, valid_masks, args, g=g, d=d)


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
        description='PANDA_GAN: Patch-based Anomaly-driven Pseudo-absence Generation using GAN',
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
        mlflow.set_experiment("PANDA_GAN_single_run")
        main(build_args())
    else:
        mlflow.set_experiment(f"PANDA_GAN_optuna/{datetime.now().strftime('%Y%m%d_%H%M')}")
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
