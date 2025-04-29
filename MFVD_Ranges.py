# -*- coding: utf-8 -*-
"""
Created on Thu Apr  3 11:45:37 2025

@author: johlun
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt

with h5py.File('V://controlroom/data/20241126/1126DataUnwrapped.hdf','r') as f:
    kesy=list(f.keys())
    kesy2=[i[4:] for i in kesy]
    kesy2.sort(key=int)
    kesy=['page'+i for i in kesy2[:]]
    
    k01phs=[]
    k02phs=[]
    
    k01fill=[]
    k02fill=[]

    for key in kesy:
        try:
            k01phs.append(f[key]['phs'][-2])
        
            k02phs.append(f[key]['phs'][-1])
            
            k01fill.append(f[key]['filltime'][-2])

            k02fill.append(f[key]['filltime'][-1])
        except:
            print(key)
            
print('k02 phase', np.amin(k02phs),np.amax(k02phs),(np.amax(k02phs)-np.amin(k02phs))/2)
print('k01 phase', np.amin(k01phs),np.amax(k01phs),(np.amax(k01phs)-np.amin(k01phs))/2)

print('k02 filltime', np.amin(k02fill),np.amax(k02fill),(np.amax(k02fill)-np.amin(k02fill))/2)
print('k01 filltime', np.amin(k01fill),np.amax(k01fill),(np.amax(k01fill)-np.amin(k01fill))/2)