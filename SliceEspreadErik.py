# -*- coding: utf-8 -*-
"""
Extracting slice and full energy spread and bunch length and chirp from images.
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter #Smoothing for chirp fits?

wd='C:\\Users\\johlun\\Documents\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)
f=h5py.File('data/1009BC1SXScanClean.hdf','r')#20kScanLPSim

BC1Sx=np.linspace(3,9.6,25)
BC1Sx2=np.repeat(BC1Sx,5)

kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2]

# if 'page2' in kesy:
#     kesy=kesy[:-2]

def Gauss(x, A, B,C):
    y = A/(B*np.sqrt(2*np.pi))*np.exp(-1*((x-C)/B)**2)
    return y

listl=[]
binl=[]
maxel=[]
maxcl=[]
imsumsl=[]

order=2
sp='Chirp'
sumll=range(0,1200,100)

#CAM10 Conversions
#X
pix2mmX=0.00722543#0.00588 #mm/px
pix2ps=360/(330)*6.9*pix2mmX**-1 #px/ps 30.8131e12*360*2.9985e9 Sept 2023:9.96257

#Y
pix2mmY=0.00726744 #mm/px
dispscrn10=10.160 #mm/% 0.323443 BC1
pix2perc=pix2mmY**-1*dispscrn10

im_shape=f['page1']['Y'][:].shape

def spreader(sp, cam=False):
    edgex=np.linspace((-im_shape[0]/2)/pix2ps,(im_shape[0]/2)/pix2ps,im_shape[0]) #in px 858+/-125
    edgey=np.linspace(-im_shape[1]/2/pix2perc,im_shape[1]/2/pix2perc,im_shape[1]) #disp =1.016 m/% -524 608
    if cam:
        if sp=='Slice':
            for i in kesy:
                testsli=np.rot90(f[i]['Y'][:])[:] #2 fs per bckt, 20 fs window [:,40:50] looks gud
                meansli=np.argmax(np.sum(testsli,axis=0))
                testsli=testsli[:,meansli-25:meansli+25]
                edge=edgey
                # try:
                #     parameters, covariance = curve_fit(Gauss, edge, np.sum(testsli,axis=1))
                # except:
                #     print(i)
                # listl.append(parameters)
                binl.append([np.sum(testsli,axis=1),edge])
        if sp=='E':
            for i in kesy:
                testsli=np.rot90(f[i]['Y'][:])[:] #2 fs per bckt, 20 fs window [:,40:50] looks gud
                edge=edgey
                parameters, covariance = curve_fit(Gauss, edge, np.sum(testsli,axis=1))
                listl.append(parameters)
                binl.append([np.sum(testsli,axis=1),edge])
        if sp=='Bunch':
            for i in kesy:
                testsli=np.rot90(f[i]['Y'][:])[:] #2 fs per bckt, 20 fs window [:,40:50] looks gud
                edge=edgex
                tempsum=np.sum(testsli[:],axis=0) #900:925
                # parameters, covariance = curve_fit(Gauss, edge, tempsum)
                # listl.append(parameters)
                binl.append([tempsum,edge])
                # plt.figure()
                # plt.imshow(testsli[900:925])
        if sp=='Chirp':
            for i in kesy:
                im=np.rot90(f[i]['Y'][:])[:]
                imsums=np.array([savgol_filter(np.sum(im[int(j):int(j)+1],axis=0),55,2) for j in sumll[:-1]])
                maxr=np.array([np.argmax(j) for j in im])
                maxr2=np.array([np.argmax(j) for j in imsums])
                
                maxc=np.array([im[i][maxr[i]] for i in range(len(im))]) #Counts in max point
                maxc2=np.array([imsums[i][maxr2[i]] for i in range(len(imsums))]) #Counts in max point
                
                
                maxe=np.array([edgex[i] for i in maxr])
                maxe2=np.array([edgex[i] for i in maxr2])
                
                fitsumedge=[np.flip(edgey)[j] for j in sumll[1:]]
                
                fitsum_for_fit=[]
                maxe_for_fit=[]
                
                for i in range(len(fitsumedge)):
                    if maxc2[i]>20.0:
                        fitsum_for_fit.append(fitsumedge[i])
                        maxe_for_fit.append(maxe2[i])
                        
                if order==2:
                    fit=np.polyfit(fitsum_for_fit,maxe_for_fit,2,full=True) #w=maxc,np.flip(edgey)
                else:
                    fit=np.polyfit(np.flip(edgey)[50:],maxe[50:],1,full=True)
                fit=fit[:2]
                listl.append(fit[0])
                binl.append(fit[1][0])
                maxel.append(maxe2[:])
                maxcl.append(maxc2)
                imsumsl.append(imsums)
                # plt.figure()
                # plt.plot(edgex[40:60],maxe[40:60],color='r')
                # plt.plot(edgex[40:60],fit[0][0]*edgex[40:60]+fit[0][1],color='r')
                
spreader(sp,True)
listl=np.asarray(listl)

def plotfit(indx,cam=False):
    edgex=np.linspace((-im_shape[0]/2)/pix2ps,(im_shape[0]/2)/pix2ps,im_shape[0]) #in px 858+/-125
    edgey=np.linspace(-im_shape[1]/2/pix2perc,im_shape[1]/2/pix2perc,im_shape[1]) #disp =1.016 m/% -524 608
    if sp=='Chirp':
        i=kesy[indx]
        if cam:
            im=np.rot90(f[i]['Y'])[:]
            edgex=edgex[:]
            plt.figure()
            plt.imshow(im,extent=[edgex[0],edgex[-1],edgey[0],edgey[-1]],aspect='equal', 
                       cmap=mpl.colormaps['jet'],interpolation='None')
            plt.colorbar()
            edgepl=[edgey[i] for i in sumll[1:]]
            plt.scatter(maxel[indx],np.flip(edgepl),color='r',marker='+')
            fitcut=(2,1140)
            if order==2:
                plt.plot((listl[indx][0]*edgey**2+listl[indx][1]*edgey+listl[indx][2])[fitcut[0]:fitcut[1]],edgey[fitcut[0]:fitcut[1]],
                          label=f'{listl[indx][0]:.3f} ps$^-$$^2$ \n  {listl[indx][1]:.3f} ps$^-$$^1$ \n {listl[indx][2]:.3f}',
                          color='y',linestyle='--')
            else:
                plt.plot((listl[indx][0]*edgey+listl[indx][1])[fitcut[0]:fitcut[1]],edgey[fitcut[0]:fitcut[1]],
                          label='Chirp='+str(round(listl[indx][0],3))+'ps$^{-1}$',color='y',linestyle='--')
            plt.xlabel('$\Delta$t [ps]')
            plt.ylabel('$\Delta$E/E [%]')
            plt.title(f'BC1 SX Amp = {BC1Sx2[indx]:.3f} A')
            # plt.legend(fontsize='small')
            # plt.savefig(f'figs/1009BC1SXFit.png',dpi=600,bbox_inches='tight')
    else:
        # fit_y = Gauss(binl[indx][1], listl[indx,0], listl[indx,1],listl[indx,2])
        mean = np.average(binl[indx][1], weights=binl[indx][0])
        var = np.average((binl[indx][1] - mean)**2, weights=binl[indx][0])
        stdfs=1000*np.sqrt(var)
        stdmm=np.sqrt(var)*pix2ps*pix2mmX
        # plt.plot(binl[indx][1], fit_y, '-', label='fit $\sigma$='+str(round(listl[indx,1],3)))
        if sp=='Bunch':
            plt.plot(binl[indx][1], binl[indx][0], '-', label=f'data RMS = {stdfs:.3f} fs') #SX = {BC1Sx[indx]:.3f} A,
            plt.xlabel('$\Delta$t [ps]')
            print(f'stat mean={mean:.4f} ps and std={stdfs:.4f} fs ({stdmm:.4f} mm)')
        else:
            plt.plot(binl[indx][1], binl[indx][0], '-', label=f'RMS = {np.sqrt(var):.3f} %')
            plt.xlabel('$\Delta$E/E [%]')
            print(f'stat mean={mean:.4f} % and std={np.sqrt(var):.4f} %')

        plt.legend(fontsize='x-small')
        
        return stdmm

plotfit(110,True)

listlmean=np.array([np.mean(listl[i:i+5,0]) for i in range(0,len(listl),5)])
plt.figure()
plt.plot(BC1Sx2,listl[:,0],'+')
plt.plot(BC1Sx,listlmean,'+',color='r', label='Mean')
plt.xlabel('BC1 SX Current [A]')
plt.ylabel('Quadratic Chirp Component')
plt.legend()
# plt.savefig('figs/1009BC1SXScanQuadChirpv2.png', dpi=400)

#%%
hl=[[] for i in kesy]
call=['Slice','E','Bunch','Chirp'] #Saving done in this order
for i in range(4):
    listl=[]
    binl=[]
    maxel=[]
    spreader(call[i],True)
    if call[i]=='Chirp':
        if order==2:
            for j in range(len(kesy)):
                hl[j].append((listl[j][1]))
        else:
            for j in range(len(kesy)):
                hl[j].append((listl[j][0]))
    else:
        for j in range(len(kesy)):
            hl[j].append(abs(listl[j][1]))
'''
hf=h5py.File('data/spreadschirpCam2K01.hdf','w')
hl=np.asarray(hl)
for i in range(len(hl)):
    hf.create_dataset('page'+str(i+1),data=hl[i])
    
hf.close()
'''
#%%
f.close()
