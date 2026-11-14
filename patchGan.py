# patchGan.py
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Conv2D, LeakyReLU, Input, BatchNormalization
from tensorflow.keras.models import Model

eps = 1e-8


def patchgan_discriminator_model(img_size, channels, nf=64):
    """
    Small-context pixel-aligned PatchGAN discriminator (Option B).
    Input: (H, W, C) channels_last. Output: (H, W, 1) logits map (same spatial dims).
    """
    inp = Input((img_size, img_size, channels))
    x = Conv2D(nf, kernel_size=3, strides=1, padding='same')(inp)
    x = LeakyReLU(0.3)(x)

    x = Conv2D(nf, kernel_size=3, strides=1, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)

    x = Conv2D(nf, kernel_size=3, strides=1, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.3)(x)

    x = Conv2D(nf, kernel_size=1, strides=1, padding='same', use_bias=False)(x)
    x = LeakyReLU(0.3)(x)

    logits = Conv2D(1, kernel_size=1, strides=1, padding='same')(x)  # (N,H,W,1) logits
    return Model(inputs=inp, outputs=logits, name="PatchDiscriminator")

def masked_disc_loss(D, x_real, x_fake, keep_mask, lambda_gp=10.0):
    logits_real = D(x_real, training=True)
    logits_fake = D(x_fake, training=True)

    denom = tf.reduce_sum(keep_mask) + eps
    loss_real = tf.reduce_sum(-logits_real * keep_mask) / denom  # maximize real scores
    loss_fake = tf.reduce_sum(logits_fake * keep_mask) / denom   # minimize fake scores

    w_loss = loss_real + loss_fake

    gp = gradient_penalty(D, x_real, x_fake, keep_mask)
    return w_loss + lambda_gp * gp

def gradient_penalty(D, x_real, x_fake, keep_mask):
    batch_n = tf.shape(x_real)[0]
    alpha = tf.random.uniform([batch_n, 1, 1, 1], 0.0, 1.0)
    interpolated = alpha * x_real + (1 - alpha) * x_fake

    with tf.GradientTape() as tape:
        tape.watch(interpolated)
        logits_interp = D(interpolated, training=True)
        masked = tf.reduce_sum(logits_interp * keep_mask) / (tf.reduce_sum(keep_mask) + eps)

    grads = tape.gradient(masked, interpolated)
    norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2, 3]) + eps)
    gp = tf.reduce_mean((norm - 1.0) ** 2)
    return gp

def masked_adv_loss_for_generator(D, x_fake, keep_mask):
    logits_fake = D(x_fake, training=True)

    denom = tf.reduce_sum(keep_mask) + eps
    return tf.reduce_sum(-logits_fake * keep_mask) / denom

