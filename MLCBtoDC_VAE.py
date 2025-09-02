# -*- coding: utf-8 -*-
"""
Created on Thu Jun 27 10:51:45 2024

@author: johlun
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

from IPython import display
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import time
import h5py
from sklearn.model_selection import train_test_split

batch_size = 32

hdf5_path='data/SwissFEL_Cband_Dech_Matched.hdf'

f=h5py.File(hdf5_path,'r') #1018FilltimeScanClean no image after 1320
print('File Open')

X=f['dech']['Y'][:]

Y=f['band']['Y'][:]
print('X and Y formed')

X=np.asarray(X)
Y=np.asarray(Y)

XR=X
YR=Y

X,Xtest,Y,Ytest=train_test_split(X,Y,test_size=0.1,shuffle=True,random_state=1)
im_shape=Y[0].shape
im_shape_in=X[0].shape
f.close()

Y=np.float32(np.reshape(Y,(len(Y),im_shape[0],im_shape[1],1)))
Ytest=np.float32(np.reshape(Ytest,(len(Ytest),im_shape[0],im_shape[1],1)))
X=np.float32(np.reshape(X,(len(X),im_shape_in[0],im_shape_in[1],1)))
Xtest=np.float32(np.reshape(Xtest,(len(Xtest),im_shape_in[0],im_shape_in[1],1)))

train_dataset = (tf.data.Dataset.from_tensor_slices(X).batch(batch_size))
test_dataset = (tf.data.Dataset.from_tensor_slices(Xtest).batch(batch_size))

Ytrain_dataset = (tf.data.Dataset.from_tensor_slices(Y).batch(batch_size))
Ytest_dataset = (tf.data.Dataset.from_tensor_slices(Ytest).batch(batch_size))

#%% MODEL
class CVAE(tf.keras.Model):
  """Convolutional variational autoencoder."""

  def __init__(self, latent_dim):
    super(CVAE, self).__init__()
    self.latent_dim = latent_dim
    
    self.encoder = tf.keras.Sequential([
    tf.keras.layers.InputLayer(input_shape=(300, 150, 1)),
    tf.keras.layers.Conv2D(32, kernel_size=3, strides=2, activation='relu'),  # (150, 75, 32)
    tf.keras.layers.Conv2D(64, kernel_size=3, strides=2, activation='relu'),  # (75, 37, 64)
    tf.keras.layers.Flatten(),  # 75*37*64
    tf.keras.layers.Dense(latent_dim + latent_dim),  # for mean and logvar
    ])
    
    # self.encoder = tf.keras.Sequential(
    #     [
    #         tf.keras.layers.InputLayer(input_shape=(im_shape_in[0],im_shape_in[1], 1)),
    #         tf.keras.layers.Conv2D(
    #             filters=32, kernel_size=3, strides=(2, 2), activation='relu'),
    #         tf.keras.layers.Conv2D(
    #             filters=64, kernel_size=3, strides=(2, 2), activation='relu'),
    #         tf.keras.layers.Flatten(),
    #         # No activation
    #         tf.keras.layers.Dense(latent_dim + latent_dim),
    #     ]
    # )

    self.decoder = tf.keras.Sequential([
        tf.keras.layers.InputLayer(input_shape=(latent_dim,)),
    
        # Fully connected to 64 * 63 * 8 feature map
        tf.keras.layers.Dense(units=64 * 63 * 8, activation='relu'),
        tf.keras.layers.Reshape(target_shape=(64, 63, 8)),  # starting from small
    
        # Upsample 1: (64, 63) → (128, 126)
        tf.keras.layers.Conv2DTranspose(64, kernel_size=3, strides=2, padding='same', activation='relu'),
    
        # Upsample 2: (128, 126) → (256, 252)
        tf.keras.layers.Conv2DTranspose(32, kernel_size=3, strides=2, padding='same', activation='relu'),
    
        # Final resize to match exact output shape (250, 600)
        tf.keras.layers.Conv2DTranspose(16, kernel_size=3, strides=1, padding='same', activation='relu'),
        tf.keras.layers.Resizing(250, 600),  # Force final size
        tf.keras.layers.Conv2D(1, kernel_size=3, strides=1, padding='same'),
    ])

    # self.decoder = tf.keras.Sequential(
    #     [
    #         tf.keras.layers.InputLayer(input_shape=(latent_dim,)),
    #         tf.keras.layers.Dense(64, activation='relu'),
    #         tf.keras.layers.Dense(units=im_shape[0]/2*im_shape[1]/2*64, activation=tf.nn.relu),
    #         tf.keras.layers.Reshape(target_shape=(im_shape[0]*2,im_shape[1]*2,4)),
    #         tf.keras.layers.Conv2D(
    #             filters=8, kernel_size=3, strides=1, padding='same',
    #             activation='relu'),
    #         tf.keras.layers.MaxPooling2D(pool_size=(2,2),strides=2), #(200,600,8)
    #         tf.keras.layers.Reshape(target_shape=(im_shape[0],im_shape[1],8)),
    #         tf.keras.layers.Conv2D( 
    #             filters=4, kernel_size=3, strides=1, padding='same',
    #             activation='relu'),
    #         tf.keras.layers.MaxPooling2D(pool_size=(2,2),strides=2), #(100,300,4)
    #         tf.keras.layers.Reshape(target_shape=(im_shape[0],im_shape[1],1)),
    #         tf.keras.layers.Conv2D(
    #             filters=1, kernel_size=3, strides=1, padding='same'),
    #     ]
    # )

  # @tf.function
  def sample(self, eps=None):
    if eps is None:
      eps = tf.random.normal(shape=(100, self.latent_dim))
    return self.decode(eps, apply_sigmoid=False)

  def encode(self, x):
    mean, logvar = tf.split(self.encoder(x), num_or_size_splits=2, axis=1)
    return mean, logvar

  def reparameterize(self, mean, logvar):
    eps = tf.random.normal(shape=mean.shape)
    return eps * tf.exp(logvar * .5) + mean

  def decode(self, z, apply_sigmoid=False):
    logits = self.decoder(z)
    if apply_sigmoid:
      probs = tf.sigmoid(logits)
      return probs
    return logits

optimizer = tf.keras.optimizers.Adam(10e-4)


def log_normal_pdf(sample, mean, logvar, raxis=1):
  log2pi = tf.math.log(2. * np.pi)
  return tf.reduce_sum(
      -.5 * ((sample - mean) ** 2. * tf.exp(-logvar) + logvar + log2pi),
      axis=raxis)


def compute_loss(model, x,y):
  # print('HI')
  mean, logvar = model.encode(x)
  z = model.reparameterize(mean, logvar)
  predim = model.sample(z)
  cross_ent = tf.losses.mae(predim, y)
  logpx_z = -tf.reduce_sum(cross_ent, axis=[1, 2])
  logpz = log_normal_pdf(z, 0., 0.)
  logqz_x = log_normal_pdf(z, mean, logvar)
  return -tf.reduce_mean(logpx_z + logpz - logqz_x)

train_loss_hist=[]
# @tf.function
def train_step(model, x, y, optimizer):
  """Executes one training step and returns the loss.

  This function computes the loss and gradients, and uses the latter to
  update the model's parameters.
  """
  loss_forlist = tf.keras.metrics.Mean()

  with tf.GradientTape() as tape:
    loss = compute_loss(model, x, y)
    # forlist=loss_forlist(compute_loss(model, x, y))
  # elbo = forlist.result()
  # train_loss_hist.append(elbo)
  gradients = tape.gradient(loss, model.trainable_variables)
  optimizer.apply_gradients(zip(gradients, model.trainable_variables))

epochs = 75
# set the dimensionality of the latent space to a plane for visualization later
latent_dim = 32
num_examples_to_generate = 4

# keeping the random vector constant for generation (prediction) so
# it will be easier to see the improvement.
# random_vector_for_generation = tf.random.normal(
#     shape=[num_examples_to_generate, latent_dim])
model = CVAE(latent_dim)

def generate_and_save_images(model, epoch, test_sample):
  mean, logvar = model.encode(test_sample)
  z = model.reparameterize(mean, logvar)
  predictions = model.sample(z)
  fig = plt.figure(figsize=(16, 8))

  for i in range(predictions.shape[0]):
    plt.subplot(4, 8, i + 1)
    plt.imshow(predictions[i, :, :, 0], cmap='gray')
    plt.axis('off')
    
  for i in range(predictions.shape[0]):
    plt.subplot(4, 8, i + predictions.shape[0] + 1)
    plt.imshow(Ytest_sample[i, :, :, 0], cmap='gray')
    plt.axis('off')
    
  plt.tight_layout()
  # tight_layout minimizes the overlap between 2 sub-plots
  plt.savefig('figs/image_at_epoch_{:04d}.png'.format(epoch))
  plt.show()
#%% TRAINING
# Pick a sample of the test set for generating output images
assert batch_size >= num_examples_to_generate
for test_batch in test_dataset.take(1):
  test_sample = test_batch[0:num_examples_to_generate,:, :]
for Ytest_batch in Ytest_dataset.take(1):
  Ytest_sample = Ytest_batch[0:num_examples_to_generate,:, :]
Ytest_sample=Ytest_sample.numpy()

generate_and_save_images(model, 0, test_sample)
# optimizer=tf.keras.optimizers.Adam(5e-3)

test_loss_hist=[]
for epoch in range(1, epochs + 1):
  if epoch==20:
     optimizer=tf.keras.optimizers.Adam(5e-4)
  if epoch==45:
     optimizer=tf.keras.optimizers.Adam(2.5e-4)
  if epoch==65:
     optimizer=tf.keras.optimizers.Adam(1e-4)

  start_time = time.time()
  for train_x, train_y in zip(train_dataset,Ytrain_dataset):
    train_step(model, train_x,train_y, optimizer)
  end_time = time.time()

  loss = tf.keras.metrics.Mean()
  for test_x,test_y in zip(test_dataset,Ytest_dataset):
    loss(compute_loss(model, test_x,test_y))
  elbo = -loss.result()
  test_loss_hist.append(-elbo)
  display.clear_output(wait=False)
  print('Epoch: {}, Test set ELBO: {}, time elapse for current epoch: {}'
        .format(epoch, elbo, end_time - start_time))
  # generate_and_save_images(model, epoch, test_sample)
#%% EVAL
mean, logvar = model.encode(Xtest)
z = model.reparameterize(mean, logvar)
Ypred= model.sample(z)
Ypred=np.reshape(Ypred,np.shape(Ytest))

diff=abs(Ytest-Ypred)

def plotim(i,save=''):
    Ypim=np.rot90(Ypred[i])
    Yim=np.rot90(Ytest[i])
    diffim=np.rot90(diff[i])
    
    fig,[ax1,ax2,ax3]=plt.subplots(1,3,sharey=True)
    fig.tight_layout()
    ax1.imshow(Ypim,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
    ax1.set_title('Prediction')
    ax1.set_ylabel('$\Delta$E/E [%]')
    ax1.plot(len(Ypim)-np.sum(Ypim,axis=0)*2,color='r')
    ax1.plot(np.sum(Ypim,axis=1)*3, range(len(Ypim)),color='r')
    ax1.set_yticks([0,100,200,300,400,500,599])
    ax1.set_yticklabels([0.215 , 0.143, 0.072,0.0,  -0.072,  -0.143,-0.215]) 
    ax1.set_xticks([0,100,199])
    ax1.set_xticklabels([-90.5,  0.    ,  90.5]) 
    ax2.imshow(Yim,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
    ax2.plot(len(Ypim)-(np.sum(Yim,axis=0))*2,color='r')
    ax2.plot(np.sum(Yim,axis=1)*3, range(len(Ypim)),color='r')
    ax2.set_title('Measured')
    ax2.set_xlabel('t [fs]')
    ax2.set_xticks([0,100,199])
    ax2.set_xticklabels([-90.5,  0.    ,  90.5]) 
    ax3.imshow(diffim,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
    ax3.set_title('Abs. Diff.')
    ax3.set_xticks([0,100,199])
    ax3.set_xticklabels([-90.5,  0.    ,  90.5]) 
    if len(save)>0:
        plt.savefig('Figs/'+str(save),dpi=200,bbox_inches='tight')
        

Ytest2=[np.matrix.flatten(i) for i in Ytest]
Ypred2=[np.matrix.flatten(i) for i in Ypred]
diff2=[np.matrix.flatten(i) for i in diff]


rmsl=[(np.mean((i/np.amax(i))**2))**(1/2) for i in diff2]
print(f'Normalized RMS: {np.mean(rmsl):.3f}')

meantrue=[i-np.mean(i) for i in Ytest2]
Rl=[1-sum(diff2[i]**2)/sum(meantrue[i]**2) for i in range(len(diff2))]
print(f'SLAC Score [R²]: {np.mean(Rl):.3f}')

plotim(np.argmax(Rl),save='best_temp.png')
