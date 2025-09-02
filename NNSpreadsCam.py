#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NN predicting energy, slice energy spreads and bunch length.
"""

import tensorflow as tf
import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os
from typing import List, Optional, Union, Tuple


wd='C:\\Users\\johlun\\OneDrive - Lund University\\Dokument\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

def scheduler(epoch, lr):
    decay_rate = 0.5
    decay_step = 100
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


##### DATA #####
# f=h5py.File('data/0904_1018FilltimeScanRegion.hdf','r')
fy=h5py.File('Data/1126_Spreads3.hdf','r')

kesy=list(fy.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2]


Xr=np.asarray([fy[i]['X'][:] for i in kesy])
Yr1=np.asarray([fy[i]['Y'][:] for i in kesy])


Ynana=np.isnan(Xr)

y0=np.where(Ynana)
y0=np.unique(y0[0])
Xr=np.delete(Xr,y0,axis=0)
Yr1=np.delete(Yr1,y0,axis=0)


norms=[np.amax(abs(Yr1[:,i])) for i in range(4)]

Yr=Yr1
Yr[:,0]=Yr1[:,0]/norms[0]
Yr[:,1]=Yr1[:,1]/norms[1]
Yr[:,2]=Yr1[:,2]/norms[2]
Yr[:,3]=Yr1[:,3]/norms[3]
# Xr[:,0]=Xr[:,0]/np.amax(Xr[:,0])
# Xr[:,1]=Xr[:,1]/np.amax(Xr[:,1])

xl=np.where(Yr[:,1][3000:5000]>0.6) #Necessary cleaning for 1126_spreads3
x0=[xi+3000 for xi in xl]
Xr=np.delete(Xr,x0,axis=0)
Yr=np.delete(Yr,x0,axis=0)
                
X,Xtest,Y,Ytest=train_test_split(Xr[:,list(range(10))+list(range(-4,-1))],Yr,test_size=0.1,shuffle=True)#1126[:,list(range(10))+list(range(-4,-1))]#FERMI[:,60:]

# f.close()

#%%### MODEL ####

model= tf.keras.models.Sequential()

def buildModel(model,modelname,inputs,labels,trainb=True): 
    model.add(tf.keras.layers.Dense(250, activation='tanh'))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Dense(250, activation='tanh'))
    #model.add(tf.keras.layers.Dense(200, activation='relu'))
    #model.add(tf.keras.layers.Dropout(0.5))
    model.add(tf.keras.layers.Dense(len(labels[0]), activation='linear'))

    mcp_save = tf.keras.callbacks.ModelCheckpoint('Nets/mdl'+modelname+'_wts.hdf5', 
                                                  save_best_only=True, 
                                                  monitor='val_loss', 
                                                  mode='min')
    
    schedul= tf.keras.callbacks.LearningRateScheduler(scheduler)
    
    model.compile(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=15e-5),loss='MSE')
    if trainb:
        history=model.fit(inputs,labels,batch_size=64,epochs=400, validation_split=0.05, callbacks=[mcp_save,schedul], verbose=1)
        
        plot_loss(history,modelname)
    
        model.load_weights('Nets/mdl'+modelname+'_wts.hdf5')
    else:
        history=model.fit(inputs,labels,batch_size=5000,epochs=1, validation_split=0.01)

        model.load_weights('Nets/mdl'+modelname+'_wts_best.hdf5')
        
    return history

history=buildModel(model, '1126_BP',X, Y,True)
#%%# EVAL ####
# Ytest=np.delete(Ytest,210,axis=0)
# Xtest=np.delete(Xtest,210,axis=0)

YpredEdge=model.predict(Xtest)

model.evaluate(Xtest,Ytest)

# if np.amax(Ytest[:,0]<0.5):

for i in range(4):
    YpredEdge[:,i]*=norms[i]
    Ytest[:,i]*=norms[i]
#%%
fig,((ax1,ax2),(ax3,ax4))=plt.subplots(2,2,figsize=(7, 7))

y0=np.where(YpredEdge[:,3]<-50)
Ytest[y0,3]=0.0
YpredEdge[y0,3]=0.0

# fig.tight_layout()

line=np.linspace(np.amin(Ytest[:,0]),np.amax(Ytest[:,0]),100)
ax1.plot(line,line,linestyle='--',color='black')
x1=ax1.scatter(Ytest[:,0],YpredEdge[:,0],marker='.',label='Slice $\sigma_E$')# ,c=Xtest[:,-2])
ax1.legend(prop={'size':8})
ax1.set_xlabel('Truth [%]') 
ax1.set_ylabel('Prediction [%]') 

line=np.linspace(np.amin(Ytest[:,1]),np.amax(Ytest[:,1]),100)
ax2.plot(line,line,linestyle='--',color='black')
ax2.scatter(Ytest[:,1],YpredEdge[:,1],marker='.',label='Full $\sigma_E$')#,c=Xtest[:,-2])
ax2.legend(prop={'size':8})
ax2.set_xlabel('Truth [%]')
ax2.set_ylabel('Prediction [%]')

line=np.linspace(np.amin(Ytest[:,2]),np.amax(Ytest[:,2]),100)
ax3.plot(line,line,linestyle='--',color='black')
ax3.scatter(Ytest[:,2],YpredEdge[:,2],marker='.',label='Bunch Length FWHM$_t$')#,c=Xtest[:,-2])
ax3.legend(prop={'size':8})
ax3.set_ylabel('Prediction [ps]')
ax3.set_xlabel('Truth [ps]')


line=np.linspace(np.amin(Ytest[:,3]),np.amax(Ytest[:,3]),100)
ax4.plot(line,line,linestyle='--',color='black')
ax4.scatter(Ytest[:,3],YpredEdge[:,3],marker='.',label='Chirp')#,c=Xtest[:,-2])
ax4.legend()
ax4.set_xlabel('Truth [/ps$^2$]')
ax4.set_ylabel('Prediction [/ps$^2$]')

hspace=0.35
plt.subplots_adjust( wspace=hspace )

# plt.savefig('Figs/SwissFEL_XBAND_FOMPredictions_FWHMBL.png',dpi=300,bbox_inches='tight')

diffsE=Ytest[:,0]-YpredEdge[:,0]
diffE=Ytest[:,1]-YpredEdge[:,1]
diffB=Ytest[:,2]-YpredEdge[:,2]
diffC=Ytest[:,3]-YpredEdge[:,3]

RMSX=np.sum(diffsE**2/len(diffsE))**(1/2)
RMSY=np.sum(diffE**2/len(diffE))**(1/2)

RMSB=np.sum(diffB**2/len(diffB))**(1/2)
RMSC=np.sum(diffC**2/len(diffC))**(1/2)

print(f'RMS slice E: {RMSX:.5f}%, RMS full E: {RMSY:.5f}%, RMS Bunch: {RMSB*1000:.5f} fs, RMS Chirp: {RMSC:.5f} /ps')
#%%
fig,((ax1,ax2),(ax3,ax4))=plt.subplots(2,2,figsize=(7, 7))#,width_ratios=[5,5,5,5])

props=dict(boxstyle='round', facecolor='none', alpha=0.5)

ax1.hist(diffsE,bins=50)
ax1.text(0.05,0.95,f"$\sigma$= {RMSX:.5f}%",verticalalignment='top',transform=ax1.transAxes,bbox=props)
ax1.set_xlabel(r'Error Slice $\sigma_E$ [%]')

ax2.hist(diffE,bins=50)
ax2.text(0.05,0.95,f"$\sigma$= {RMSY:.5f}%",verticalalignment='top',transform=ax2.transAxes,bbox=props)
ax2.set_xlabel(r'Error $\sigma_E$ [%]') 

ax3.hist(diffB,bins=50)
ax3.text(0.05,0.95,f"$\sigma$= {RMSB*1000:.5f} fs",verticalalignment='top',transform=ax3.transAxes,bbox=props)
ax3.set_xlabel(r'Error FWHM$_t$ [ps]') 

ax4.hist(diffC,bins=50)
ax4.text(0.050,0.95,f"$\sigma$= {RMSC:.4f} /ps$^2$",verticalalignment='top',transform=ax4.transAxes,bbox=props)
ax4.set_xlabel('Error Chirp [/ps$^2$]') #

# plt.savefig('Figs/SwissFEL_XBAND_FOMPredictions_FWHMBL_hist.png',dpi=300,bbox_inches='tight')
