# -*- coding: utf-8 -*-
"""
Created on Wed Aug 28 13:55:37 2024

@author: johlun
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt

CVAE_file=h5py.File('resultimgs_CVAE_seed.h5','r')
CNN_file=h5py.File('Data/resultimgs_CNN_seed.h5','r')

CVAE_pred=CVAE_file['Pred'][:]
CVAE_diff=CVAE_file['Diff'][:]
CNN_pred=CNN_file['Pred'][:]
CNN_diff=CNN_file['Diff'][:]

labels=CVAE_file['Labels'][:]

CVAE_file.close()
CNN_file.close()
#%%
def plotim(i,save=''):
    
    CNNpim=np.rot90(labels[i])
    Yim=np.rot90(CNN_pred[i])
    CVAEim=np.rot90(CVAE_pred[i])
    
    fig,[ax1,ax2,ax3]=plt.subplots(1,3,sharey=True)
    fig.tight_layout()
    ax1.imshow(CNNpim,vmin=0,vmax=max(np.matrix.flatten(labels[i])))
    ax1.set_title('Measured')
    ax1.set_ylabel('$\Delta$E/E [%]')
    ax1.plot(len(CNNpim)-10-np.sum(CNNpim,axis=0),color='r') #try cmap='gist_heat_r'
    ax1.plot(np.sum(CNNpim,axis=1)*3-10, range(len(CNNpim)),color='r')
    ax1.set_yticks([0,100,200,300,400,500,599])
    ax1.set_yticklabels([0.215 , 0.143, 0.072,0.0,  -0.072,  -0.143,-0.215]) 
    ax1.set_xticks([0,100,199])
    ax1.set_xticklabels([-90.5,  0.    ,  90.5]) 
    ax2.imshow(Yim,vmin=0,vmax=max(np.matrix.flatten(labels[i])))
    ax2.plot(len(CNNpim)-10-(np.sum(Yim,axis=0)),color='r')
    ax2.plot(np.sum(Yim,axis=1)*3-20, range(len(CNNpim)),color='r')
    ax2.set_title('CNN Prediction')
    ax2.set_xlabel('t [fs]')
    ax2.set_xticks([0,100,199])
    ax2.set_xticklabels([-90.5,  0.    ,  90.5]) 
    ax3.imshow(CVAEim,vmin=0,vmax=max(np.matrix.flatten(labels[i])))
    ax3.plot(len(CNNpim)-10-(np.sum(CVAEim,axis=0)),color='r')
    ax3.plot(np.sum(CVAEim,axis=1)*3-10, range(len(CNNpim)),color='r')
    ax3.set_title('CVAE Prediction')
    ax3.set_xticks([0,100,199])
    ax3.set_xticklabels([-90.5,  0.    ,  90.5]) 
    if len(save)>0:
        plt.savefig('Figs/'+str(save),dpi=200,bbox_inches='tight')
        
plotim(70)

#%%

CVAE_bprof=[np.sum(np.rot90(CVAE_pred[i]),axis=0) for i in range(len(CVAE_pred))]
CVAE_eprof=[np.sum(np.rot90(CVAE_pred[i]),axis=1) for i in range(len(CVAE_pred))]
CNN_bprof=[np.sum(np.rot90(CNN_pred[i]),axis=0) for i in range(len(CVAE_pred))]
CNN_eprof=[np.sum(np.rot90(CNN_pred[i]),axis=1) for i in range(len(CVAE_pred))]
label_bprof=[np.sum(np.rot90(labels[i]),axis=0) for i in range(len(CVAE_pred))]
label_eprof=[np.sum(np.rot90(labels[i]),axis=1) for i in range(len(CVAE_pred))]

CVAE_bl=[np.std(i) for i in CVAE_bprof]
CNN_bl=[np.std(i) for i in CNN_bprof]
label_bl=[np.std(i) for i in label_bprof]

CVAE_el=[np.std(i) for i in CVAE_eprof]
CNN_el=[np.std(i) for i in CNN_eprof]
label_el=[np.std(i) for i in label_eprof]

plt.figure()
plt.scatter(label_bl,CVAE_bl,marker='.',label='CVAE')
plt.scatter(label_bl,CNN_bl,marker='.',label='CNN')
plt.legend()
plt.figure()
plt.scatter(label_el,CVAE_el,marker='.',label='CVAE')
plt.scatter(label_el,CNN_el,marker='.',label='CNN')
plt.legend()
