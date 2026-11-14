from datetime import datetime
import numpy as np
import tensorflow as tf
from keras import Model, Input
from keras._tf_keras.keras import backend as K
from keras.src.layers import Dense, Activation, Lambda
from keras.src.optimizers import Adam
from keras.src.utils import plot_model
from model import generator_model, feature_extractor


def sum_of_residual(y_true, y_pred):
    return K.mean(K.abs(y_true - y_pred))


def L2_residual(y_true, y_pred):
    return K.mean(K.square(y_true - y_pred))


def spatial_residual(y_true, y_pred):
    return K.abs(y_true - y_pred)


def anomaly_detector(args, g=None, d=None):

    # Load or create generator
    if g is None or d is None:
        print("No generator is received, creating new generator...")
        g = generator_model(args.zdims, args.imgsize, args.channels)

    # Create feature extractor from discriminator
    intermediate_model = feature_extractor(args, d)
    intermediate_model.trainable = False

    # Extract generator's computation (skip input layer)
    # This allows us to add a trainable input transformation
    g_functional = Model(
        inputs=g.layers[1].input,
        outputs=g.layers[-1].output,
        name='Generator_Functional'
    )
    g_functional.trainable = False


    aInput = Input(shape=(args.zdims,), name='anomaly_latent_input')


    gInput = Dense(args.zdims, trainable=True, name='latent_mapper')(aInput)
    gInput = Activation('tanh', name='tanh_activation')(gInput)
    gInput = Lambda(lambda x: x * 3, name='scale_activation')(gInput)

    # Forward pass through generator and feature extractor
    G_out = g_functional(gInput)  # Generated image
    D_out = intermediate_model(G_out)  # Discriminator features

    # Create model with two outputs: [generated_image, discriminator_features]
    model = Model(
        inputs=aInput,
        outputs=[G_out, D_out],
        name='Anomaly_Detector'
    )

    lr = 0.002
    model.compile(
        loss=[sum_of_residual, sum_of_residual],
        loss_weights=[0.5, 0.5],
        optimizer=Adam(learning_rate=lr)
    )

    # Save architecture
    try:
        plot_model(
            model,
            to_file='./model_images/anomaly_detector.png',
            show_shapes=True
        )
    except Exception as e:
        print(f"Warning: Could not save anomaly detector plot: {e}")

    return model


def compute_anomaly_score(args, model, x, mask, iterations=1, d=None, verbose=1, use_masking=True):
    intermediate_model = feature_extractor(args, d)
    d_x = intermediate_model.predict(x, verbose=0)

    if use_masking:
        mask = mask.astype(np.int32)
        n_valid = np.sum(mask)
        print(f"Valid pixels in mask: {n_valid} / {mask.size} ({100 * n_valid / mask.size:.2f}%)")

        if n_valid == 0:
            print("⚠️ Warning: No valid pixels found! Disabling masking.")
            use_masking = False
            mask = np.ones((x.shape[0],), dtype=np.int32)
    else:
        # No masking - all pixels are valid
        mask = np.ones((x.shape[0],), dtype=np.int32)

    z = np.random.normal(0, 1, size=(1, args.zdims))

    history = model.fit(
        z,
        [x, d_x],
        batch_size=1,
        epochs=iterations,
        verbose=verbose,
        sample_weight=[mask, mask]
    )

    similar_data, _ = model.predict(z, verbose=0)
    final_loss = history.history['loss'][-1]

    # if use_masking:
    x_np = x[0]
    similar_np = tf.squeeze(similar_data, axis=0) * mask
    residual_map = np.mean(np.abs(x_np - similar_np), axis=-1)
    masked_residual = np.mean(residual_map * mask)

    d_similar = intermediate_model.predict(similar_data, verbose=0)
    feature_diff = np.abs(d_x - d_similar)
    feature_map = np.mean(feature_diff[0], axis=-1)

    if feature_map.shape == mask.shape:
        masked_feature = np.mean(feature_map[mask])
    else:
        masked_feature = np.mean(feature_diff)

    score = 0.5 * masked_residual + 0.5 * masked_feature

    if verbose > 0:
        print(f"  Original loss: {final_loss:.6f}")
        print(f"  Masked score:  {score:.6f}")

    return score, similar_data


def anomaly_detection(raster_files, valid_masks, args, g=None, d=None):

    print("\n" + "=" * 60)
    print("RUNNING ANOMALY DETECTION")
    print("=" * 60)

    print("Building the model...")
    detector_model = anomaly_detector(args, g=g, d=d)

    print(f"Found {len(raster_files)} raster files")

    all_scores = {}

    for i, (patch, mask) in enumerate(zip(raster_files, valid_masks)):
        print(f"\n[{i + 1}/{len(raster_files)}] Processing raster {i}")

        # patch is already (H, W, C) float32 — no need to reload
        x_in = patch.reshape(1, args.imgsize, args.imgsize, args.channels)
        mask = mask.reshape(1, args.imgsize, args.imgsize, 1)

        print(f"  Input patch shape: {x_in.shape}, mask shape: {mask.shape}")

        score, _ = compute_anomaly_score(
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
