# -*- coding: utf-8 -*-
"""
Created on Mon Aug 21 13:47:48 2023

@author: johlun
"""
import h5py
import numpy as np
import matplotlib.pyplot as plt

f=h5py.File('V:/controlroom/data/20230925/TDC/PhaseScan795.hdf')

pix2mm=0.00722543#59382422802850355##0.00588 #mm/px
pix2ps=1e15/(360*2.9985e9)*5.65671*pix2mm #px/ps 30.813

kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:]]

degl=np.array([f[i]['im2']['phs'][0][0] for i in kesy])
imgl=[f[i]['im2']['img'][:] for i in kesy]
suml1=[np.sum(f[i]['im2']['img'][:],axis=1) for i in kesy]

pixmax=np.array([np.argmax(i) for i in suml1])
mmmax=pixmax*pix2mm
fi=np.polyfit(degl, mmmax, 1)

suml=[np.sum(f[i]['im'+str(j)]['img'][:],axis=1) for i in kesy for j in range(1,6)]
pixmax2=np.array([np.argmax(i) for i in suml])
mmmax2=pixmax2*pix2mm
mmmax2s=[np.mean(i) for i in mmmax2.reshape(10,5)]

fi=np.polyfit(degl[:], mmmax2s[:], 1)

plt.scatter(np.repeat(degl,5),mmmax2,marker='+')
plt.plot(degl,fi[0]*degl+fi[1],label='k={} mm/deg'.format(round(fi[0],5)),color='r')
plt.legend()
plt.xlabel('TDC Phase [deg]')
plt.ylabel('Scrn 10 x pos [mm]')
# plt.savefig('Figs/Scrn10Calib0925795V.png',dpi=200)

f.close()

