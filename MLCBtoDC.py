import numpy as np
np.object=np.object_
np.bool=np.bool_
np.int=int
import tensorflow as tf
import h5py
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os
from typing import List, Optional, Union, Tuple
from scipy import signal
import cv2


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
  plt.savefig('figs/latest_loss.png', dpi=200)

def aligner(Timg, Pimg):
    corr=signal.correlate(Pimg,Timg,mode='same')
    y,x=np.unravel_index(np.argmax(corr),corr.shape)
    center_y,center_x=Pimg.shape[0]//2,Pimg.shape[1]//2
    offset_y,offset_x=y - center_y, x- center_x
    M=np.float32([[1.,0.,-offset_x],[0.,1.,-offset_y]])
    aligned_Pimg=cv2.warpAffine(Pimg,M,(Timg.shape[1],Timg.shape[0]))
    return aligned_Pimg

class generator:
    def __init__(self, file):
        self.file = file

    def __call__(self):
        with h5py.File(self.file, 'r') as hf:
            for key in kesy:
                yield f[key]['Y'][:]

#### DATA #####
print('Loading data.')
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
print('file closed.')

#%%### MODEL ####
model= tf.keras.models.Sequential()

def buildModel(model,modelname,inputs,labels,trainb=True): 
    model.add(tf.keras.layers.Reshape((np.prod(im_shape_in),)))
    model.add(tf.keras.layers.Dense(256, activation='relu'))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Dense(128, activation='relu'))
    model.add(tf.keras.layers.Dense(64, activation='relu'))
    model.add(tf.keras.layers.Dense(128, activation='relu'))
    model.add(tf.keras.layers.Dense(256, activation='relu'))
    model.add(tf.keras.layers.Dense(np.prod(im_shape)))
    model.add(tf.keras.layers.Reshape(im_shape))

    

    mcp_save = tf.keras.callbacks.ModelCheckpoint('Nets/mdl'+modelname+'_wts.hdf5', 
                                                  save_best_only=True, 
                                                  monitor='val_loss', 
                                                  mode='min')

    schedul= tf.keras.callbacks.LearningRateScheduler(scheduler,verbose=1)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=15e-4,clipnorm=1),loss='MAE')

    if trainb:
        print('Start training')
        history=model.fit(inputs,labels,batch_size=32,epochs=100, validation_split=0.01, callbacks=[mcp_save,schedul], verbose=1)
   
        plot_loss(history,modelname)
    
        model.load_weights('Nets/mdl'+modelname+'_wts.hdf5')
    else:
        history=model.fit(inputs,labels,batch_size=5000,epochs=1, validation_split=0.01)

        model.load_weights('Nets/mdl'+modelname+'_wts_best.hdf5')

buildModel(model, 'SwissFEL_Dech_Converter',X, Y,False)
#%% ### EVAL ###

model.evaluate(Xtest,Ytest)

Ypred=np.reshape(model.predict(Xtest),np.shape(Ytest))

Ypred=np.array([aligner(Ytest[i], Ypred[i]) for i in range(len(Ypred))])

diff=abs(Ytest-Ypred)

#MAX IV
# #X
# pix2mmX=0.00588 #mm/px
# pix2ps=360/(330)*2.7*pix2mmX**-1 #px/ps

# #Y
# pix2mmY=0.00588 #mm/px
# dispscrn10=10.160 #mm/%
# pix2perc=pix2mmY**-1*dispscrn10 #px/%

#FERMI
#X
# pix2mmX=84.4**-1 #mm/px
# pix2ps=360/(330)*2.33*pix2mmX**-1 #px/ps

# #Y
# pix2mmY=65.6**-1 #mm/px
# dispscrn10=17.160 #mm/%
# pix2perc=pix2mmY**-1*dispscrn10 #px/%

#SwissFEL
#X
pix2mmX=0.00882854
pix2ps=360/(330)*30.3*pix2mmX**-1/1000 #35 for test set, 49 for scans

#Y
pix2mmY=0.0088349
dispscrn10=1.15
pix2perc=pix2mmY**-1*dispscrn10

def plotim(i,save='', yprofamp=3, xprofamp=3, order=(1,0)):
    if order[0]==0:
        Ypim=(Ypred[i])
        Yim=(Ytest[i])
        diffim=(diff[i])
    else:
        Ypim=np.rot90(Ypred[i])
        Yim=np.rot90(Ytest[i])
        diffim=np.rot90(diff[i])
    
    if order[0]==0:
        yticks=np.array([0,im_shape[order[0]]/2,im_shape[order[0]]-10])
        ylab=np.round(np.array([-im_shape[order[0]]/2,0,im_shape[order[0]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[1]]/2,im_shape[order[1]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[1]]/2,0,im_shape[order[1]]/2])/pix2ps,1)
        
    else:
        yticks=np.array([0,im_shape[order[0]]/4,im_shape[order[0]]/2,3*im_shape[order[0]]/4,im_shape[order[0]]-10])
        ylab=np.round(np.array([-im_shape[order[0]]/2,-im_shape[order[0]]/4,0,im_shape[order[0]]/4,im_shape[order[0]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[1]]/2,im_shape[order[1]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[1]]/2,0,im_shape[order[1]]/2])/pix2ps,1)
    
    fig,[ax1,ax2,ax3]=plt.subplots(1,3,sharey=True)
    fig.tight_layout()
    #fig.suptitle('TDC Results '+str(i),y=0.8)
    
    ax1.imshow(Ypim,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
    ax1.set_title('Prediction')
    ax1.set_ylabel('$\Delta$E/E [%]')
    ax1.plot(len(Ypim)-np.sum(Ypim,axis=0)*xprofamp,color='r')
    ax1.plot(np.sum(Ypim,axis=1)*yprofamp, range(len(Ypim)),color='r')
    ax1.set_yticks(yticks) 
    ax1.set_yticklabels(ylab) 
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xlab)
    
    ax2.imshow(Yim,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
    ax2.plot(len(Ypim)-(np.sum(Yim,axis=0))*xprofamp,color='r')
    ax2.plot(np.sum(Yim,axis=1)*yprofamp, range(len(Ypim)),color='r')
    ax2.set_title('Measured')
    ax2.set_xlabel('t [fs]')
    ax2.set_xticks(xticks)
    ax2.set_xticklabels(xlab)
    
    ax3.imshow(diffim,vmin=0,vmax=max(np.matrix.flatten(Ytest[i])))
    ax3.set_title('Abs. Diff.')
    ax3.set_xticks(xticks)
    ax3.set_xticklabels(xlab)
    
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

medianindex=np.argsort(Rl)[len(Rl)//2]

plotim(medianindex,save='median_temp_conv.png')

plt.figure()
plt.plot(Rl)
plt.ylabel(r"$R^2$ Score")
plt.xlabel("Test set index")
plt.savefig('figs/SwissTestScore_conv.png',dpi=250)

plt.figure()
plt.hist(Rl,bins=50)
# plt.xlim(np.median(Rl)-0.1,1)
plt.xlabel(r"$R^2$ Score")
plt.ylabel("Counts")
plt.vlines(np.median(Rl),0,10,colors='r',linestyle='--')
plt.savefig('figs/SwissRHist_conv.png',dpi=200)

