# -*- coding: utf-8 -*-
"""
Created on Mon Aug 14 11:45:47 2023

@author: johlun
"""

import matplotlib.pyplot as plt
import h5py
import numpy as np


f=h5py.File('data/spreadsslicedimages.hdf','r')

kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2]

bl={key:f[key][2] for key in kesy}
bl=sorted(bl.items(),reverse=True,key=lambda bls:bls[1])
plotting=[bli[1] for bli in bl]
blkey=[bli[0] for bli in bl]

plt.plot(plotting)
plt.ylabel('Bunch Length [ps]')
f.close()