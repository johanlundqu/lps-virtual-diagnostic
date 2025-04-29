# -*- coding: utf-8 -*-
"""
Created on Mon Aug 21 13:47:48 2023

@author: johlun
"""
import h5py
import numpy as np
import matplotlib.pyplot as plt

f=h5py.File('V://controlroom/data/20240226/scrn9phsscanv1.hdf')

pix2mm=0.00588##0.00588 #mm/px 722543#
pix2ps=360/(330)*13.76*pix2mm**-1 #px/ps 30.813

kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:]]

degl=np.array([f[i]['im2']['phs'][0][0] for i in kesy])
imgl=[f[i]['im2']['img'][:] for i in kesy]
suml1=[np.sum(f[i]['im2']['img'][:],axis=1) for i in kesy]

pixmax=np.array([np.argmax(i) for i in suml1])
mmmax=pixmax*pix2mm
#fi=np.polyfit(degl, mmmax, 1)

suml=[np.sum(f[i]['im'+str(j)]['img'][:,400:800],axis=1) for i in kesy for j in range(1,len(f['page1'].keys())+1)]
pixmax2=np.array([np.argmax(i) for i in suml])
mmmax2=pixmax2*pix2mm
mmmax2s=[np.mean(i) for i in mmmax2.reshape(len(kesy),len(f['page1'].keys()))]
mmmax2std=[np.std(i) for i in mmmax2.reshape(len(kesy),len(f['page1'].keys()))]

fi=np.polyfit(degl[:], mmmax2s[:], 1,w=[1/i for i in mmmax2std],full=True)

try:
    fi,res=fi[0],fi[1][0]
except:
    fi,res=fi[0],0.0
    
plt.errorbar(degl,mmmax2s,yerr=mmmax2std,marker='+',linestyle='none')
plt.plot(degl,fi[0]*degl+fi[1],label='k={} mm/deg, residual={}'.format(round(fi[0],5),round(res,3)),color='r',linestyle='--')
plt.legend()
plt.grid()
plt.xlabel('TDC Phase [deg]')
plt.ylabel('Scrn 9 x pos [mm]')
# plt.savefig('/mxn/groups/operators/controlroom/data/20240226/Scrn09Calib920V3point.png',dpi=200)

print(f'{fi[0]:.3f},{len(mmmax2)/len(mmmax2s):.3f}')

f.close()

