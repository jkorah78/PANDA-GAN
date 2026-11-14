#  coding:utf-8

import os
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import plot_model
import model
import tensorflow as tf
from patchGan import (
    masked_disc_loss,
    masked_adv_loss_for_generator
)


class DCGAN():

    def __init__(self, args):

        self.img_size = args.imgsize
        self.channels = args.channels
        self.z_dim = args.zdims
        self.epochs = args.epoch
        self.batch_size = args.batchsize
        self.lrg = args.lrg
        self.lrd = args.lrd

        # Optimizers
        self.d_opt = Adam(learning_rate=self.lrd, beta_1=0.5)
        self.g_opt = Adam(learning_rate=self.lrg, beta_1=0.5)

        # Create output directories
        self._create_directories()

        # Build models
        print("Building discriminator (PatchGAN)...")
        self.d = model.discriminator_model(self.img_size, self.channels)
        self._save_model_architecture(self.d, 'discriminator.png')

        print("Building generator...")
        self.g = model.generator_model(self.z_dim, self.img_size, self.channels)
        self._save_model_architecture(self.g, 'generator.png')

        print("Building combined model (Generator + Discriminator)...")
        self.d_on_g = model.generator_discriminator_combined(self.g, self.d, self.z_dim)
        self._save_model_architecture(self.d_on_g, 'd_on_g.png')

        # Compile models
        self.g.compile(loss='mse', optimizer=self.g_opt)
        self.d_on_g.compile(loss='mse', optimizer=self.g_opt)
        self.d.trainable = True
        self.d.compile(loss='mse', optimizer=self.d_opt)

        print(f"Models initialized successfully!")
        print(f"  Image size: {self.img_size}x{self.img_size}")
        print(f"  Channels: {self.channels}")
        print(f"  Latent dims: {self.z_dim}")



    def _create_directories(self):
        """Create necessary output directories."""
        dirs = ['./result/', './model_images/', './saved_model/']
        for d in dirs:
            os.makedirs(d, exist_ok=True)



    def _save_model_architecture(self, model, filename):
        """Save model architecture diagram."""
        try:
            plot_model(
                model,
                to_file=f'./model_images/{filename}',
                show_shapes=True,
                show_layer_names=True,
                rankdir='TB',
                expand_nested=True
            )
            print(f"  [saved] Model architecture -> ./model_images/{filename}")
        except Exception as e:
            print(f"  [warning] Could not save model plot: {e}")



    @tf.function
    def train(self, x_real, masks, g_steps=6):

        x_real = tf.constant(x_real, dtype=tf.float32)
        masks = tf.constant(masks, dtype=tf.float32)

        batch_n = tf.shape(x_real)[0]
        z = tf.random.normal([batch_n, self.z_dim])

        keep = tf.expand_dims(masks, axis=-1)

        # -------------------- D update --------------------
        with tf.GradientTape() as tape_d:
            x_fake = self.g(z, training=True)
            d_loss = masked_disc_loss(self.d, x_real, tf.stop_gradient(x_fake), keep)

        d_grads = tape_d.gradient(d_loss, self.d.trainable_variables)
        self.d_opt.apply_gradients(zip(d_grads, self.d.trainable_variables))

        # -------------------- G update --------------------
        for _ in range(g_steps):
            z = tf.random.normal([batch_n, self.z_dim])
            with tf.GradientTape() as tape_g:
                x_fake = self.g(z, training=True)
                g_loss = masked_adv_loss_for_generator(self.d, x_fake, keep)

            g_grads = tape_g.gradient(g_loss, self.g.trainable_variables)
            self.g_opt.apply_gradients(zip(g_grads, self.g.trainable_variables))

        return d_loss, g_loss

