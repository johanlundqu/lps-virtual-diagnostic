import tensorflow as tf
import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import os
from typing import List, Optional, Union, Tuple
from skimage.metrics import structural_similarity as ssim
from scipy import signal
import cv2

wd='C:\\Users\\johlun\\OneDrive - Lund University\\Dokument\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

def scheduler(epoch, lr):
    decay_rate = 0.5
    decay_step = 10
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
  
def mssim2(y_true, y_pred):
  y_pred = tf.reshape(y_pred,[-1,620,1216,1])
  y_true = tf.reshape(y_true,[-1,620,1216,1])
  loss = (tf.reduce_mean(tf.image.ssim(y_true, y_pred, 1.0)))**-1
  return loss

def aligner(Timg, Pimg):
    corr=signal.correlate(Pimg,Timg,mode='same')
    y,x=np.unravel_index(np.argmax(corr),corr.shape)
    center_y,center_x=Pimg.shape[0]//2,Pimg.shape[1]//2
    offset_y,offset_x=y - center_y, x- center_x
    M=np.float32([[1.,0.,-offset_x],[0.,1.,-offset_y]])
    aligned_Pimg=cv2.warpAffine(Pimg,M,(Timg.shape[1],Timg.shape[0]))
    return aligned_Pimg
    

##### DATA #####

f=h5py.File('data/SwissFEL_CBand_v2_TestSet.hdf','r') #1018FilltimeScanClean no image after 1320

kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:]]


X=[f[i]['X'][:] for i in kesy[:]]

Y=[f[i]['Y'][:] for i in kesy[:]]

X=np.asarray(X)
Y=np.asarray(Y)
# np.append(X,Xex)
# np.append(Y,Yex)

### CLEANING ###
#Strange high phases for MAX IV
x0=np.where(X[:,0]>300)

X=np.delete(X,x0,axis=0)
Y=np.delete(Y,x0,axis=0)

#Double summing images
Ys=[np.sum(np.sum(i,axis=0)) for i in Y]
Ys=np.asarray(Ys)

y0=np.where(Ys<200)
X=np.delete(X,y0,axis=0)
Y=np.delete(Y,y0,axis=0)

Ys2=[np.sum(np.sum(i,axis=0)) for i in Y]

Ynana=np.isnan(Y)

y0=np.where(Ynana)
y0=np.unique(y0[0])
X=np.delete(X,y0,axis=0)
Y=np.delete(Y,y0,axis=0)

#Max pixel cleaning for SwissFEL step sets
# ymam=np.array([np.amax(i) for i in Y])
# y0=np.where(ymam<1.2)
# X=np.delete(X,y0,axis=0)
# Y=np.delete(Y,y0,axis=0)

print(np.amin(X[:,-1]),np.amax(X[:,-1]),np.amin(X[:,-2]),np.amax(X[:,-2]))

# Y=Y*f['page1']['norm'][-1]/600

XR=X
YR=Y

norm_phs01=np.amax(X[:,0])
norm_phs02=np.amax(X[:,1])
# norm_img=np.amax(Y)
# X[:,0]=X[:,0]/np.amax(X[:,0])
# X[:,1]=X[:,1]/np.amax(X[:,1])

X,Xtest,Y,Ytest=train_test_split(X[:],Y,test_size=0.9,shuffle=True,random_state=1)
im_shape=Y[0].shape
f.close()

#%%### MODEL ####
model= tf.keras.models.Sequential()

def buildModel(model,modelname,inputs,labels,trainb=True): 
    model.add(tf.keras.layers.Dense(100, activation='relu'))
    model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Dense(100, activation='relu'))
    # model.add(tf.keras.layers.Dense(256, activation='relu'))
    # model.add(tf.keras.layers.Dense(units=100*300*32, activation=tf.nn.relu))
    # model.add(tf.keras.layers.Reshape(target_shape=(200,600,8)))
    # model.add(tf.keras.layers.Conv2D( 
    #         filters=4, kernel_size=3, strides=1, padding='same',
    #         activation='relu'))
    # model.add(tf.keras.layers.MaxPooling2D(pool_size=(2,2),strides=2)) #(100,300,4)
    # model.add(tf.keras.layers.Reshape(target_shape=(200,600,1)))
    # model.add(tf.keras.layers.Conv2D(
    #         filters=1, kernel_size=3, strides=1, padding='same'))
    model.add(tf.keras.layers.Dense(np.prod(im_shape))) #Used with best0207
    model.add(tf.keras.layers.Reshape((int(im_shape[0]/2),int(im_shape[1]/2),4)))
    model.add(tf.keras.layers.Conv2D(4, (4,4), padding='same',activation='relu'))
    model.add(tf.keras.layers.Reshape((im_shape[0],im_shape[1],1)))
    model.add(tf.keras.layers.Conv2D(1, (5,5), padding='same',activation='relu'))


    mcp_save = tf.keras.callbacks.ModelCheckpoint('Nets/mdl'+modelname+'_wts.hdf5', 
                                                  save_best_only=True, 
                                                  monitor='val_loss', 
                                                  mode='min')
    
    schedul= tf.keras.callbacks.LearningRateScheduler(scheduler,verbose=1)
    
    model.compile(optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=15e-3,clipnorm=1),loss='MAE')

    if trainb:
        history=model.fit(inputs,labels,batch_size=32,epochs=40, validation_split=0.01, callbacks=[mcp_save,schedul], verbose=1)
   
        plot_loss(history,modelname)
    
        model.load_weights('Nets/mdl'+modelname+'_wts.hdf5')
    else:
        history=model.fit(inputs,labels,batch_size=5000,epochs=1, validation_split=0.01)

        model.load_weights('Nets/mdl'+modelname+'_wts_GPU.hdf5')

buildModel(model, 'SwissFEL_XCBand_C_v2',X, Y,False)
#%% ### EVAL ###

model.evaluate(Xtest,Ytest)

Ypred=np.reshape(model.predict(Xtest),np.shape(Ytest))

Ypred=np.array([aligner(Ytest[i], Ypred[i]) for i in range(len(Ypred))])

diff=abs(Ytest-Ypred)

#MAX IV
# #X
# pix2mmX=0.00588 #mm/px
# deg2ps=(1/2.998e9)/360*1e12 #ps/deg
# pix2ps=deg2ps**-1*2.70745*pix2mmX**-1 #px/ps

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
pix2ps = 30.82 *pix2mmX**-1/1000 #35 for test set, 49 for step scans, 41.18 for X-band, 30.82 for C

#Y
pix2mmY=0.0088349
dispscrn10=1.15#3.45 xband, 1.15 cband
pix2perc=pix2mmY**-1*dispscrn10

def plotim(i,save='', yprofamp=3, xprofamp=3, order=(0,1)):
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
        
# plotim(1)
        
#for i in range(len(Ytest)): #Real im span in mm = 3.125 mm, in Delta E % = 0.6085222555260256 %, x span = 1.25 mm = 0.7621951219512195 ps


Ytest2=[np.matrix.flatten(i) for i in Ytest]
Ypred2=[np.matrix.flatten(i) for i in Ypred]
diff2=[np.matrix.flatten(i) for i in diff]

meantrue=[i-np.mean(i) for i in Ytest2]
Rl=[1-sum(diff2[i]**2)/sum(meantrue[i]**2) for i in range(len(diff2))]
print(f'Coeff. of Determination [R²]: {np.mean(Rl):.3f}')

rmsl=[(np.mean((i/np.amax(i))**2))**(1/2) for i in diff2]
print(f'Normalized RMS: {np.mean(rmsl):.3f}')
# corr=[signal.correlate(Ytest[i], Ypred[i]) for i in range(len(Ytest))]
# corr_amax=[np.amax(i) for i in corr]

medianindex=np.argsort(Rl)[len(Rl)//2]

plotim(medianindex,save='best_temp.png')
#%%
# plt.figure()
# plt.plot(Rl)
# plt.ylabel(r"$R^2$ Score")
# plt.xlabel("Test set index")
# plt.savefig('figs/SwissTestScore.png',dpi=250)

plt.figure()
plt.hist(Rl,bins=50)
# plt.hist(corr_amax,bins=50)
# plt.xlim(np.median(Rl)-0.1,1)
plt.xlabel(r"$R^2$ Score")
plt.ylabel("Counts")
plt.vlines(np.median(Rl),0,10,colors='r',linestyle='--')
# plt.savefig('figs/xband_hist.png',dpi=250)



