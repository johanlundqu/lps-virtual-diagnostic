# -*- coding: utf-8 -*-
"""
Created on Wed Jun 14 10:53:30 2023

@author: johlun
"""

from __future__ import print_function, division

from tensorflow import keras as keras
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Input, Dense, Reshape, Flatten, Dropout
from tensorflow.keras.layers import BatchNormalization, Activation, ZeroPadding2D
from tensorflow.keras.layers import LeakyReLU
from tensorflow.keras.layers import UpSampling2D, Conv2D
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.optimizers import Adam
import h5py
import matplotlib.pyplot as plt

from skimage.metrics import structural_similarity as ssim

import sys

import numpy as np

import os

wd='C:\\Users\\johlun\\Documents\\Python Scripts\\gantest'

if os.getcwd()!=wd:
    os.chdir(wd)

class GAN():
    def __init__(self):
        self.img_rows = 100#28
        self.img_cols = 100#28
        self.channels = 1
        self.img_shape = (self.img_rows, self.img_cols, self.channels)
        self.latent_dim = 4 #100

        optimizer = Adam(0.0002, 0.5)

        # Build and compile the discriminator
        self.discriminator = self.build_discriminator()
        self.discriminator.compile(loss='MSE',
            optimizer=optimizer,
            metrics=['accuracy'])

        # Build the generator
        self.generator = self.build_generator()
        self.generator.compile(loss='MSE', optimizer=optimizer)

        # The generator takes noise as input and generates imgs
        z = Input(shape=(self.latent_dim,))
        img = self.generator(z)

        # For the combined model we will only train the generator
        self.discriminator.trainable = True

        # The discriminator takes generated images as input and determines validity
        validity = self.discriminator(img)

        # The combined model  (stacked generator and discriminator)
        # Trains the generator to fool the discriminator
        self.combined = Model(z, validity)
        self.combined.compile(loss='MSE', optimizer=optimizer)


    def build_generator(self):

        model = Sequential()

        model.add(Dense(256, input_dim=self.latent_dim))
        model.add(LeakyReLU(alpha=0.2))
        model.add(BatchNormalization(momentum=0.8))
        model.add(Dense(512))
        model.add(LeakyReLU(alpha=0.2))
        model.add(BatchNormalization(momentum=0.8))
        model.add(Dense(1024))
        model.add(LeakyReLU(alpha=0.2))
        model.add(BatchNormalization(momentum=0.8))
        model.add(Dense(np.prod(self.img_shape), activation='tanh'))
        #model.add(Reshape(self.img_shape))
        model.add(Reshape((10,10,100)))
        model.add(Conv2D(100, (3,3), padding='same',activation='relu'))
        model.add(Reshape((25,25,16)))
        model.add(Conv2D(16, (4,4), padding='same',activation='relu'))
        model.add(Reshape((100,100,1)))
        model.add(Conv2D(1, (5,5), padding='same',activation='relu'))

        model.summary()

        noise = Input(shape=(self.latent_dim,))
        img = model(noise)

        return Model(noise, img)

    def build_discriminator(self):

        model = Sequential()

        model.add(Flatten(input_shape=self.img_shape))
        model.add(Dense(512))
        model.add(LeakyReLU(alpha=0.2))
        model.add(Dense(256))
        model.add(LeakyReLU(alpha=0.2))
        model.add(Dense(4))
        model.summary()

        img = Input(shape=self.img_shape)
        validity = model(img)

        return Model(img, validity)

    def train(self, epochs, batch_size=128, sample_interval=50):

        # Load the dataset
        #(X_train, _), (_, _) = mnist.load_data()
        f=h5py.File('data/20kScanCSRONHMSlice.hdf','r')
        scanfphs01=h5py.File('data\scanphs01csr.hdf','r')
        scanfphs02=h5py.File('data\scanphs02csr.hdf','r')
        scanfvolt01=h5py.File('data\scanvolt01csr.hdf','r')
        scanfvolt02=h5py.File('data\scanvolt02csr.hdf','r')
        scanlphs01=scanfphs01['page1']['columns']['phs01']
        scanlphs02=scanfphs02['page1']['columns']['phs02']
        scanlvolt01=scanfvolt01['page1']['columns']['volt01']
        scanlvolt02=scanfvolt02['page1']['columns']['volt02']
        kesy=list(f.keys())
        kesy2=[i[4:] for i in kesy]
        kesy2.sort(key=int)
        kesy=['page'+i for i in kesy2]
        self.X_train=np.asarray([f[i]/np.amax(f[i]) for i in kesy[:-200]])
        self.X_test=np.asarray([f[i]/np.amax(f[i]) for i in kesy[-200:]])
        self.inX=[[scanlphs01[i]/max(scanlphs01[:]),
            scanlphs02[i]/max(scanlphs02[:]),
            scanlvolt01[i]/max(scanlvolt01[:]),
            scanlvolt02[i]/max(scanlvolt02[:])] 
           for i in range(len(scanlvolt02[:])-200)]
        self.inXt=[[scanlphs01[i]/max(scanlphs01[:]),
            scanlphs02[i]/max(scanlphs02[:]),
            scanlvolt01[i]/max(scanlvolt01[:]),
            scanlvolt02[i]/max(scanlvolt02[:])] 
           for i in range(len(scanlvolt02[:])-200,2500)]
        f.close()
        scanfphs01.close()
        scanfphs02.close()
        scanfvolt01.close()
        scanfvolt02.close()
        # Rescale -1 to 1
        #X_train = X_train / 127.5 - 1.
        self.X_train = np.expand_dims(self.X_train, axis=3)
        self.inX=np.asarray(self.inX)
        # Adversarial ground truths
        valid = np.ones((batch_size, 1))
        fake = np.zeros((batch_size, 1))

        for epoch in range(epochs):

            # ---------------------
            #  Train Discriminator
            # ---------------------

            # Select a random batch of images
            idx = np.random.randint(0, self.X_train.shape[0], batch_size)
            imgs = self.X_train[idx]

            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            inX_=self.inX[idx]
            # Generate a batch of new images
            gen_imgs = self.generator.predict(inX_)

            # Train the discriminator
            #d_loss_fake = self.discriminator.train_on_batch(gen_imgs, inX_)
            d_loss_real = self.discriminator.train_on_batch(imgs, inX_)
            #d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)
            g_loss=self.generator.train_on_batch(inX_, imgs)
            #print("%d [D loss: %f, acc.: %.2f%%]" % (epoch,d_loss_real[0], 100*d_loss_real[1]))
            # ---------------------
            #  Train Generator
            # ---------------------
        #self.discriminator.trainable = False

        #for epoch in range(epochs):
            #gen_imgs = self.generator.predict(inX_)

            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            #d_pred=self.discriminator.predict(gen_imgs)
            # Train the generator (to have the discriminator label samples as valid)
            #g_loss = self.combined.train_on_batch(inX_, d_pred)

            # Plot the progress
            print ("%d [D loss: %f, acc.: %.2f%%] [G loss: %f]" % (epoch, d_loss_real[0], 100*d_loss_real[1], g_loss))# 

            # If at save interval => save generated image samples
            if epoch % sample_interval == 0:
                self.sample_images(epoch)
        print('Test Performance: G SSIM = %.5f, D RMS = %.5f' % (ssim(self.generator.predict(self.inXt).reshape(200,100,100), self.X_test), np.mean(self.discriminator.predict(self.X_test)-self.inXt)))

    def sample_images(self, epoch):
        r, c = 5, 5
        #noise = np.random.normal(0, 1, (r * c, self.latent_dim))
        idx = np.random.randint(0, self.X_train.shape[0], r*c)
        inX_=self.inX[idx]
        gen_imgs = self.generator.predict(inX_)

        # Rescale images 0 - 1
        gen_imgs = 0.5 * gen_imgs + 0.5

        fig, axs = plt.subplots(r, c)
        cnt = 0
        for i in range(r):
            for j in range(c): 
                axs[i,j].imshow(gen_imgs[cnt, :,:,0], cmap='gray')
                axs[i,j].axis('off')
                cnt += 1
        fig.savefig("images/%d.png" % epoch,dpi=100)
        plt.close()


if __name__ == '__main__':
    gan = GAN()
    gan.train(epochs=5000, batch_size=32, sample_interval=200)