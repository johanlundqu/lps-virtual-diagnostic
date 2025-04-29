# -*- coding: utf-8 -*-
"""
Created on Wed Jun 26 10:42:29 2024

@author: johlun
"""

import tensorflow as tf
import keras
from keras import layers
from keras import ops
import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os
from typing import List, Optional, Union, Tuple
from skimage.metrics import structural_similarity as ssim

wd='C:\\Users\\johlun\\Documents\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

def scheduler(epoch, lr):
    decay_rate = 0.5
    decay_step = 20
    if epoch % decay_step == 0 and epoch:
        return lr * decay_rate
    return lr

def plot_loss(history,title):
  plt.figure()  
  plt.plot(history.history['loss'], label='loss')
  plt.plot(history.history['val_loss'], label='val_loss')
  #plt.ylim([0, 10])
  plt.xlabel('Epoch')
  plt.ylabel('Error')
  plt.title(title)
  plt.legend()
  plt.grid(True)
  
def mssim2(y_true, y_pred):
  y_pred = tf.reshape(y_pred,[-1,620,1216,1])
  y_true = tf.reshape(y_true,[-1,620,1216,1])
  loss = (tf.reduce_mean(tf.image.ssim(y_true, y_pred, 1.0)))**-1
  return loss

class Sampling(layers.Layer):
    """Uses (z_mean, z_log_var) to sample z, the vector encoding a digit."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seed_generator = keras.random.SeedGenerator(1337)

    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = ops.shape(z_mean)[0]
        dim = ops.shape(z_mean)[1]
        epsilon = keras.random.normal(shape=(batch, dim), seed=self.seed_generator)
        return z_mean + ops.exp(0.5 * z_log_var) * epsilon

##### DATA #####

f=h5py.File('data/1018FilltimeScanCleanFiltered.hdf','r') #1018FilltimeScanClean no image after 1320

kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:1319]]


X=[f[i]['X'][:] for i in kesy[:]]

Y=[f[i]['Y'][:] for i in kesy[:]]

X=np.asarray(X)
Y=np.asarray(Y)

#Cleaning
x0=np.where(X[:,0]>300)

X=np.delete(X,x0,axis=0)
Y=np.delete(Y,x0,axis=0)

# Ys=[np.sum(np.sum(i,axis=0)) for i in Y]
# Ys=np.asarray(Ys)

# y0=np.where(Ys<200)
# X=np.delete(X,y0,axis=0)
# Y=np.delete(Y,y0,axis=0)

Ynana=np.isnan(Y)

y0=np.where(Ynana)
y0=np.unique(y0[0])
X=np.delete(X,y0,axis=0)
Y=np.delete(Y,y0,axis=0)

X[:,0]=X[:,0]/np.amax(X[:,0])
X[:,1]=X[:,1]/np.amax(X[:,1])

XR=X
YR=Y

X,Xtest,Y,Ytest=train_test_split(X,Y,test_size=0.1,shuffle=True)
im_shape=Y[0].shape
f.close()

#%%### MODEL ####

latent_dim = 2

encoder_inputs = keras.Input(shape=(im_shape[0], im_shape[1], 1))
x = layers.Conv2D(32, 3, activation="relu", strides=2, padding="same")(encoder_inputs)
x = layers.Conv2D(64, 3, activation="relu", strides=2, padding="same")(x)
x = layers.Flatten()(x)
x = layers.Dense(16, activation="relu")(x)
z_mean = layers.Dense(latent_dim, name="z_mean")(x)
z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
z = Sampling()([z_mean, z_log_var])
encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")
encoder.summary()


model= tf.keras.models.Sequential()

def buildModel(model,modelname,inputs,labels,trainb=True): #For 200x200 images, multiply stuff by 4
    model.add(tf.keras.layers.Dense(100, activation='relu'))
    model.add(tf.keras.layers.Dense(100, activation='relu'))
    # model.add(tf.keras.layers.Dropout(0.50))
    model.add(tf.keras.layers.Dense(np.prod(im_shape)))
    # model.add(tf.keras.layers.Reshape((int(im_shape[0]/100),int(im_shape[1]/100),10000)))
    # model.add(tf.keras.layers.Conv2D(10000, (3,3), padding='same',activation='relu'))
    model.add(tf.keras.layers.Reshape((int(im_shape[0]/2),int(im_shape[1]/2),4)))
    model.add(tf.keras.layers.Conv2D(4, (4,4), padding='same',activation='relu'))
    model.add(tf.keras.layers.Reshape((im_shape[0],im_shape[1],1)))
    model.add(tf.keras.layers.Conv2D(1, (5,5), padding='same',activation='relu'))


    mcp_save = tf.keras.callbacks.ModelCheckpoint('Nets/mdl'+modelname+'_wts.hdf5', 
                                                  save_best_only=True, 
                                                  monitor='val_loss', 
                                                  mode='min')
    
    schedul= tf.keras.callbacks.LearningRateScheduler(scheduler,verbose=1)
    
    model.compile(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-4,clipnorm=1),loss='MAE')

    if trainb:
        history=model.fit(inputs,labels,batch_size=32,epochs=100, validation_split=0.01, callbacks=[mcp_save], verbose=1)
   
        plot_loss(history,modelname)
    
        model.load_weights('Nets/mdl'+modelname+'_wts.hdf5')
    else:
        history=model.fit(inputs,labels,batch_size=5000,epochs=1, validation_split=0.01)

        model.load_weights('Nets/mdl'+modelname+'_wts_best0207.hdf5')

buildModel(model, 'CNNcamFilltimeFilteredim',X, Y,False)

#%%### EVAL ####

model.evaluate(Xtest,Ytest)

Ypred=np.reshape(model.predict(Xtest),np.shape(Ytest))

diff=abs(Ytest-Ypred)
fftYt=np.fft.fft(Ytest)
fftYp=np.fft.fft(Ypred)
ffdiff=np.fft.fft(Ytest)-np.fft.fft(Ypred) #Investigate further... Maybe individual ffts of vertical and hor slices. Also attempt reconstruction of real space with smaller part of the fourier image.

def plotim(i,fft=False,save=''):
    if fft:
        fftYpim=np.rot90(fftYp[i])
        fftYtim=np.rot90(fftYt[i])
        ffdiffim=np.rot90(ffdiff[i])
        fig,[ax1,ax2,ax3]=plt.subplots(1,3,sharey=True)
        fig.suptitle('TDC FFT',y=0.8)
        ax1.imshow(np.real(fftYpim),vmin=0,vmax=max(np.matrix.flatten(np.real(fftYt[i]))))
        ax1.set_title('Prediction')
        ax1.set_ylabel('Y []')
        #ax1.set_xticks([0,12.5,25,37.5,49])
        #ax1.set_xticklabels([-2,-1,0,1,2])
        #ax1.set_yticks([0,12.5,25,37.5,49])
        #ax1.set_yticklabels([-0.1,-0.05,0,0.05,0.1])
        ax2.imshow(np.real(fftYtim),vmin=0,vmax=max(np.matrix.flatten(np.real(fftYt[i]))))#,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
        ax2.set_title('True')
        ax2.set_xlabel('X []')
        ax3.imshow(np.real(ffdiffim),vmin=0,vmax=max(np.matrix.flatten(np.real(fftYt[i]))))#,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
        ax3.set_title('Abs. Diff.')
        #plt.savefig('BC2SCRN01Cent2',dpi=200)
    else:
        Ypim=np.rot90(Ypred[i])
        Yim=np.rot90(Ytest[i])
        diffim=np.rot90(diff[i])
        
        fig,[ax1,ax2,ax3]=plt.subplots(1,3,sharey=True)
        fig.tight_layout()
        #fig.suptitle('TDC Results '+str(i),y=0.8)
        ax1.imshow(Ypim,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
        ax1.set_title('Prediction')
        ax1.set_ylabel('$\Delta$E/E [%]')
        ax1.plot(len(Ypim)-np.sum(Ypim,axis=0),color='r')
        ax1.plot(np.sum(Ypim,axis=1)*3, range(len(Ypim)),color='r')
        ax1.set_yticks([0,100,200,300,400,500,599]) #[0,100,200,300,400]
        ax1.set_yticklabels([0.215 , 0.143, 0.072,0.0,  -0.072,  -0.143,-0.215]) #[0.304 , 0.182, 0.061,  -0.061,  -0.182,-]
        ax1.set_xticks([0,100,199])
        ax1.set_xticklabels([-90.5,  0.    ,  90.5]) #[-0.381,  0.    ,  0.381]
        ax2.imshow(Yim,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
        ax2.plot(len(Ypim)-(np.sum(Yim,axis=0)),color='r')
        ax2.plot(np.sum(Yim,axis=1)*3, range(len(Ypim)),color='r')
        ax2.set_title('Measured')
        ax2.set_xlabel('t [fs]')
        ax2.set_xticks([0,100,199])
        ax2.set_xticklabels([-90.5,  0.    ,  90.5]) #[-0.381,  0.    ,  0.381]
        ax3.imshow(diffim,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
        ax3.set_title('Abs. Diff.')
        ax3.set_xticks([0,100,199])
        ax3.set_xticklabels([-90.5,  0.    ,  90.5]) #[-0.381,  0.    ,  0.381]
        if len(save)>0:
            plt.savefig('Figs/'+str(save),dpi=200,bbox_inches='tight')
        
#for i in range(len(Ytest)): #Real im span in mm = 3.125 mm, in Delta E % = 0.6085222555260256 %, x span = 1.25 mm = 0.7621951219512195 ps

Ytest2=[np.matrix.flatten(i) for i in Ytest]
Ypred2=[np.matrix.flatten(i) for i in Ypred]
diff2=[np.matrix.flatten(i) for i in diff]


rmsl=[(np.mean((i/np.amax(i))**2))**(1/2) for i in diff2]
print(f'Normalized RMS: {np.mean(rmsl):.3f}')

meantrue=[i-np.mean(i) for i in Ytest2]
Rl=[1-sum(diff2[i]**2)/sum(meantrue[i]**2) for i in range(len(diff2))]
print(f'SLAC Score [R²]: {np.mean(Rl):.3f}')

plotim(np.argmax(Rl),save='best_temp.png')

# print(f'Mean SSIM: {ssim_loss(Ytest,Ypred):.3f}')

#rfile=h5py.File('Data/cleansave2206NoSet','r')

#rX=np.array([rfile[i]['X'][:] for i in kesy[:len(rfile.keys())]])
#rY=[rfile[i]['Y'][:] for i in kesy[:len(rfile.keys())]]
