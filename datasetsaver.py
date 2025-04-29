# -*- coding: utf-8 -*-
"""
Created on Tue Apr  4 11:09:50 2023

@author: johlun
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt

strl=['data/testsave230310streak2','data/testsave230310streak4','data/testsave230310streak6']
sxl=[0.0,-2.0,2.0]
imsave=[]
Xsave=[]
for i in range(3):
    f=h5py.File(strl[i],'r')
    bpml=np.array([float(i) for i in f['page1']['bpm'][:4,1]])
    bpml=bpml/max(abs(bpml))
    im=f['page1']['img'][:]
    
    centx=np.argmax(np.sum(im[905:1235,430:730],axis=1))+905
    centy=np.argmax(np.sum(im[905:1235,430:730],axis=0))+430
    imsave.append(im[centx-60:centx+40,centy-50:centy+50]/np.amax(im[centx-60:centx+40,centy-50:centy+50]))
    Xsave.append([sxl[i],-sxl[i]]+list(bpml))
    plt.imshow(np.rot90(im[centx-60:centx+40,centy-50:centy+50]))
    #plt.ylim(centy-50,centy+50)
    #plt.xlim(centx-50,centx+50)
    #plt.scatter(centx,centy)
    f.close()
    
with h5py.File('C:\\Users\\johlun\\Documents\\Python Scripts\\data\\realpredset.hdf','w') as hf:
#for i in range(3):
#    grp=hf.create_group('page'+str(i+1))
    hf.create_dataset('Y',data=imsave)
    hf.create_dataset('X',data=Xsave)
#hf.close()