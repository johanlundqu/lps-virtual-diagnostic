# -*- coding: utf-8 -*-
"""
Created on Tue Oct  8 12:27:49 2024

@author: johlun
"""

from matplotlib import pyplot as mp
import numpy as np

def peak(x, c):
    return np.exp(-np.power(x - c, 2) / 16.0)

def lin_interp(x, y, i, half):
    return x[i] + (x[i+1] - x[i]) * ((half - y[i]) / (y[i+1] - y[i]))

def half_max_x(x, y):
    half = max(y)/2.0
    signs = np.sign(np.add(y, -half))
    zero_crossings = (signs[0:-2] != signs[1:-1])
    zero_crossings_i = np.where(zero_crossings)[0]
    return [lin_interp(x, y, zero_crossings_i[0], half),
            lin_interp(x, y, zero_crossings_i[1], half)]

#CNN
# Yday=model.predict(Xsave)

#CVAE
mean, logvar = model.encode(np.asarray(Xsave))
z = model.reparameterize(mean, logvar)
Yday= model.sample(z)

pix2mm=0.00588
pix2ps=360/(330)*3.6*pix2mm**-1/1000
sum1=np.sum(Yday[0],axis=1)

x=enumerate(sum1)
px=[i[0] for i in tuple(x)]
x=enumerate(sum1)
w=[i[1] for i in tuple(x)]

hmx=half_max_x(px,w)

mean=np.average(px, weights=[i[0] for i in w])
var = np.average((px - mean)**2, weights=[i[0] for i in w])
rms=np.sqrt(var)
fwhm= hmx[1] - hmx[0]
print(f'FWHM: {fwhm[0]/pix2ps:.5f} fs')

#%%
plt.imshow(np.rot90(Yday[0]),cmap='gist_heat_r')
plt.colorbar()
#%%
maxsum=np.amax(sum1)
plt.plot(sum1)
plt.vlines([hmx[0],hmx[1]],ymax=maxsum/2+0.5,ymin=maxsum/2-0.5,color='r')
#%%
hf=h5py.File('Data/YdayIm3.hdf','w')
hf.create_dataset('im',data=Yday[0])
hf.close()