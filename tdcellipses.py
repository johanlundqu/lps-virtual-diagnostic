# -*- coding: utf-8 -*-
"""
Created on Thu Sep 21 15:32:11 2023

@author: johlun
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import os

wd='C:\\Users\\johlun\\Documents\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

f=h5py.File('data/PhaseScanFull360BPMs250Vv3.hdf','r')
kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2]

phsl=[f[j]['im1']['phs'][0] for j in kesy]
posl=[]
posl2=[]
for j in kesy:
    templ=[f[j][keyi]['bpm'][-17] for keyi in list(f[j].keys())]
    posl.append(np.average(templ,axis=0)) #-17 is BPM05
    templ2=[f[j][keyi]['bpm'][-15] for keyi in list(f[j].keys())] #BPM2: -15
    posl2.append(np.average(templ2,axis=0))
    
posl=np.asarray(posl)
posl2=np.asarray(posl2)

plt.scatter(posl[:,0],posl[:,1],c=phsl, marker='+')
plt.colorbar(label='TDC Phase [$^\circ$]')
plt.ylabel('Y [nm]')
plt.xlabel('X [nm]')
# plt.title('TDC at 250 V')
# plt.savefig('figs/BPM05MotionTDC250VBigger.png',dpi=500,bbox_inches='tight')

print(f'X RMS: {np.std(posl[:,0]):.3f} nm Y RMS: {np.std(posl[:,1]):.3f} nm')

L=348.144-338.294 #Distance between screens 2 and 4 according to jive.SCRN9=368.2547 SCRN4=353.8037 SCRN02=338.6656m QH3=338.294 QH5=348.144

alphax=posl[:,0]*1e-9/L
alphay=posl[:,1]*1e-9/L

alphax2=(posl[:,0]-posl2[:,0])*1e-9/L
alphay2=(posl[:,1]-posl2[:,1])*1e-9/L

plt.figure()
plt.plot(phsl,alphax*1e3)
plt.xlabel('TDC Phs [$^\circ$]')
plt.ylabel('X Angle between structures [mrad]')
# plt.savefig('figs/KickAnglevPhsX795V.png',dpi=500,bbox_inches='tight')
V_RF=alphax[-1]*3e9/np.sin((abs(phsl[np.argmin(abs(alphax))][0])-abs(phsl[-1][0]))*np.pi/180) #in V
V_scrn=(4.89082/1e3*3e9*330/360)*1e12/(30*2*np.pi*2.9985e9) #or 360/330? deg/ps?
V_RF2=alphax2[-1]*3e9/np.sin((abs(phsl[np.argmin(abs(alphax2))][0])-abs(phsl[-1][0]))*np.pi/180) #in V

plt.figure()
plt.plot(phsl,alphay*1e3)
plt.xlabel('TDC Phs [$^\circ$]')
plt.ylabel('Y Angle between structures [mrad]')
# plt.savefig('figs/KickAnglevPhsY250V.png',dpi=500,bbox_inches='tight')

f.close()
