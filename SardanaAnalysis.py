# -*- coding: utf-8 -*-
"""
Created on Wed Aug 30 10:31:45 2023

@author: johlun
"""

import h5py
import matplotlib.pyplot as plt
import numpy as np

f=h5py.File('V:/controlroom/data/20230821/TDC/SP01CAM10_FillTimeScan2.h5')
backf=h5py.File('data/cam10backg.hdf','r')
backim=backf['page1']['img'][:]
backf.close()

imsave=[]

entry=list(f.keys())
ims=f[entry[0]]['measurement']['sp01_cam_10']
Xsave=f[entry[0]]['measurement']['k01_ChannelCDelay'][:]

for im in ims:
    im=np.rot90(im)-backim
    centx=np.argmax(np.sum(im[:,400:800],axis=1)) #[905:1235,430:1200]+905
    centy=np.argmax(np.sum(im[:,400:800],axis=0))+400 #[905:1235,430:1200]+430
    
    sliceim=im[centx-250:centx+250,0:1132]#,centy-890:centy+608]
    x0,y0=np.where(sliceim<0)
    for i in range(len(x0)):
        sliceim[x0[i],y0[i]]=0
    imsave.append(sliceim/np.amax(sliceim))
    plt.figure()
    plt.imshow(np.rot90(sliceim))
f.close()

# with h5py.File('C:\\Users\\johlun\\Documents\\Python Scripts\\data\\2108K01FilltimeScanClean.hdf','w') as hf:
#     for i in range(len(imsave)):
#         grp=hf.create_group('page'+str(i+1))
#         grp.create_dataset('Y',data=imsave[i])
#         grp.create_dataset('X',data=Xsave[i])