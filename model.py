# coding: utf-8
from tensorflow.keras.models import  Model
from tensorflow.keras.layers import (
    Input, Reshape, Dense, Conv2D,
    Conv2DTranspose, LeakyReLU, Activation, BatchNormalization
)
from tensorflow.keras.utils import plot_model
from patchGan import patchgan_discriminator_model
import mlflow


def generator_model(z_dim, imgsize, channels, base_filters=64):

    # Validate imgsize
    if imgsize % 4 != 0:
        raise ValueError(
            f"imgsize must be divisible by 4 for current architecture. "
            f"Got {imgsize}. Try: 4, 8, 12, 16, 20, 24, 28, 32, etc."
        )

    # Starting spatial size (will be upsampled 2x twice = 4x total)
    # start_size = int(imgsize / 4)
    start_size = max(1, int(imgsize / 4))

    # Scale filters based on image size for better capacity
    initial_filters = 128
    mid_filters = base_filters

    # Input: latent vector
    inputs = Input((z_dim,), name='latent_input')

    # Dense layer to create initial spatial structure
    x = Dense(initial_filters * start_size * start_size, name='dense_projection')(inputs)
    x = BatchNormalization(name='bn_dense')(x)
    x = LeakyReLU(0.2, name='lrelu_dense')(x)

    # Reshape to spatial: (start_size, start_size, 128)
    x = Reshape((start_size, start_size, initial_filters), name='reshape_spatial')(x)

    # First upsampling: (start_size, start_size, 128) → (2*start_size, 2*start_size, 64)
    x = Conv2DTranspose(
        mid_filters,
        kernel_size=(4, 4),
        strides=(2, 2),
        padding='same',
        name='upsample_1'
    )(x)
    x = BatchNormalization(name='bn_up1')(x)
    x = LeakyReLU(0.2, name='lrelu_up1')(x)

    # Refinement conv
    x = Conv2D(mid_filters, (3, 3), padding='same', name='conv_refine_1')(x)
    x = BatchNormalization(name='bn_refine_1')(x)
    x = Activation('relu', name='relu_refine_1')(x)

    # Second upsampling: (2*start_size, 2*start_size, 64) → (imgsize, imgsize, 64)
    x = Conv2DTranspose(
        mid_filters,
        kernel_size=(4, 4),
        strides=(2, 2),
        padding='same',
        name='upsample_2'
    )(x)
    x = BatchNormalization(name='bn_up2')(x)
    x = LeakyReLU(0.2, name='lrelu_up2')(x)

    # Final output layer: (imgsize, imgsize, channels)
    outputs = Conv2D(
        channels,
        kernel_size=(5, 5),
        padding='same',
        activation='tanh',
        name='output_layer'
    )(x)

    model = Model(inputs=inputs, outputs=outputs, name='Generator')

    # Print summary
    model.summary()

    # Save architecture diagram
    try:
        plot_model(
            model,
            to_file='./model_images/Generator.png',
            show_shapes=True,
            show_layer_names=True
        )
    except Exception as e:
        print(f"Warning: Could not save generator architecture plot: {e}")

    return model

def discriminator_model(img_size, channels):

    return patchgan_discriminator_model(img_size, channels)

def generator_discriminator_combined(g, d, z_dim):

    # Freeze discriminator when training generator through combined model
    d.trainable = False

    ganInput = Input(shape=(z_dim,), name='gan_latent_input')
    x = g(ganInput)
    ganOutput = d(x)
    gan = Model(inputs=ganInput, outputs=ganOutput, name='GAN_Combined')

    return gan

def feature_extractor(args, d=None):

    if d is None:
        print("No discriminator received, creating new PatchGAN discriminator...")
        d = patchgan_discriminator_model(args.imgsize, args.channels)

    feature_layer_idx = 5

    print(f"Creating feature extractor from layer {feature_layer_idx}: {d.layers[feature_layer_idx].name}")

    intermediate_model = Model(
        inputs=d.input,
        outputs=d.layers[feature_layer_idx].output,
        name='Feature_Extractor'
    )
    intermediate_model.trainable = False  # frozen, never trained

    # Save architecture
    try:
        plot_model(
            intermediate_model,
            to_file='./model_images/feature_extractor.png',
            show_shapes=True
        )
    except Exception as e:
        print(f"Warning: Could not save feature extractor plot: {e}")

    return intermediate_model


