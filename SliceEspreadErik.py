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

wd='C:\\Users\\johlun\\OneDrive - Lund University\\Dokument\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

datapath='V://controlroom/data/20241126/'
filename='1126_9000Data'
f=h5py.File(datapath+filename+'.hdf','r')#20kScanLPSim

BC1Sx=np.linspace(2.4,9.4,25)
BC1Sx2=np.repeat(BC1Sx,5)

kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:]]

# if 'page2' in kesy:
#     kesy=kesy[:-2]

def Gauss(x, A, B,C):
    y = A/(B*np.sqrt(2*np.pi))*np.exp(-1*((x-C)/B)**2)
    return y

listl=[]
listlunit=[]
listlmean=[]
binl=[]
maxel=[]
maxcl=[]
imsumsl=[]
kesyremove=[]

order=2
sp='Bunch'

#CAM10 Conversions
#X
pix2mmX=0.00722543#0.00588 #mm/px
pix2ps=360/(330)*2.7*pix2mmX**-1 #px/ps 30.8131e12*360*2.9985e9 Sept 2023:9.96257 Oct [THE BIG DATASET]:7.31788

#Y
pix2mmY=0.00726744 #mm/px
dispscrn10=10.160 #mm/% 0.323443 BC1
pix2perc=pix2mmY**-1*dispscrn10

im_shape=f['page1']['Y'][:].shape
sumll=range(0,im_shape[1],int(im_shape[1]/20))
f.close()

def spreader(sp, cam=False,f=h5py.File(datapath+filename+'.hdf','r')):
    edgex=np.linspace((-im_shape[0]/2)/pix2ps,(im_shape[0]/2)/pix2ps,im_shape[0]) #in px 858+/-125
    edgey=np.linspace(-im_shape[1]/2/pix2perc,im_shape[1]/2/pix2perc,im_shape[1]) #disp =1.016 m/% -524 608
    if cam:
        if sp=='Slice':
            for i in kesy:
                try:
                    testsli=np.rot90(f[i]['Y'][:])[:] #2 fs per bckt, 20 fs window [:,40:50] looks gud
                    meansli=np.argmax(np.sum(testsli,axis=0))
                    testsli=testsli[:,meansli-25:meansli+25]
                    edge=edgey
                    bini=[np.sum(testsli,axis=1),edge]
                    mean = np.average(bini[1], weights=bini[0])
                    var = np.average((bini[1] - mean)**2, weights=bini[0]) #Compare: std_x = np.sqrt( np.trapz( xpoints_h, x * (xpoints_h - mean_x)**2 ) / np.trapz( xpoints_h, x  ) )
                    std=np.sqrt(var)
                    listl.append(std)
                    binl.append(bini)
                except:
                    kesy.remove(i)
        if sp=='E':
            for i in kesy:
                testsli=np.rot90(f[i]['Y'][:])[:] #2 fs per bckt, 20 fs window [:,40:50] looks gud
                edge=edgey
                bini=[np.sum(testsli,axis=1),edge]
                mean = np.average(bini[1], weights=bini[0])
                var = np.average((bini[1] - mean)**2, weights=bini[0])
                std=np.sqrt(var)
                listl.append(std)
                binl.append(bini)
        if sp=='Bunch':
            for i in kesy:
                testsli=np.rot90(f[i]['Y'][:])[:] #2 fs per bckt, 20 fs window [:,40:50] looks gud
                edge=edgex
                tempsum=np.sum(testsli[:],axis=0) #900:925
                bini=[tempsum,edge]
                mean = np.average(bini[1], weights=bini[0])
                var = np.average((bini[1] - mean)**2, weights=bini[0])
                std=np.sqrt(var)
                listl.append(std)
                # mean_x = np.trapz(  bini[0] * bini[1] ,bini[1]) / np.trapz( bini[0], bini[1]  )
                # listlunit.append(np.sqrt( np.trapz( bini[0] * (bini[1] - mean_x)**2, bini[1] ) / np.trapz( bini[0], bini[1]  ) ))
                # listlmean.append(mean_x)
                binl.append(bini)
        if sp=='Chirp': #ANYTHING WITH #2 IS FOR SUMMING SLICES
            for i in kesy:

                im=np.rot90(f[i]['Y'][:])[:]
                
                imsums=[]
                window_width=31
                for j in sumll[:-1]: #LOOP FOR MOVING AVERAGE FILTER
                    data=np.sum(im[int(j):int(j)+1],axis=0)
                    cumsum_vec = np.cumsum(np.insert(data, 0, 0)) 
                    ma_vec = (cumsum_vec[window_width:] - cumsum_vec[:-window_width]) / window_width
                    imsums.append(ma_vec)
                imsums=np.asarray(imsums)
                
                # imsums=np.array([savgol_filter(np.sum(im[int(j):int(j)+1],axis=0),3,51) for j in sumll[:-1]]) #SAVGOL FILTER
                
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
                    if maxc2[i]>np.amax(maxc2)/10: 
                        fitsum_for_fit.append(fitsumedge[i])
                        maxe_for_fit.append(maxe2[i])
                if len(fitsum_for_fit)==0:
                    for i in range(len(fitsumedge)):
                        fitsum_for_fit.append(fitsumedge[i])
                        maxe_for_fit.append(maxe2[i])
                        
                fitsum_for_fit=np.asarray(fitsum_for_fit)
                maxe_for_fit=np.asarray(maxe_for_fit)
                        
                if order==2:
                    fit=np.polyfit(fitsum_for_fit,maxe_for_fit,2,full=True) #w=maxc,np.flip(edgey)
                    fitunit=np.polyfit(fitsum_for_fit/100,maxe_for_fit*1e-12*2.998e8,2)
                else:
                    fit=np.polyfit(np.flip(edgey)[50:],maxe[50:],1,full=True)
                fit=fit[:2]
                listl.append(fit[0])
                listlunit.append(fitunit)
                binl.append(fit[1][0])
                maxel.append(maxe2[:])
                maxcl.append(maxc2)
                imsumsl.append(imsums)
                # plt.figure()
                # plt.plot(edgex[40:60],maxe[40:60],color='r')
                # plt.plot(edgex[40:60],fit[0][0]*edgex[40:60]+fit[0][1],color='r')
                
spreader(sp,True)
listl=np.asarray(listl)

def plotfit(indx,cam=True,f=h5py.File(datapath+filename+'.hdf','r')):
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
            # plt.title(f'BC1 SX Amp = {BC1Sx2[indx]:.3f} A')
            # plt.legend(fontsize='small')
            # plt.savefig('figs/ErikMACEx.png',dpi=600,bbox_inches='tight')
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
        
        # return stdmm

plotfit(0)

# listlmean=np.array([np.mean(listl[i:i+5,0]) for i in range(0,len(listl),5)])
# plt.figure()
# plt.plot(BC1Sx2,listl[:,0],'+')
# plt.plot(BC1Sx,listlmean,'+',color='r', label='Mean')
# plt.xlabel('BC1 SX Current [A]')
# plt.ylabel('Quadratic Chirp Component')
# plt.legend()
# plt.savefig('figs/1018BC1SXScanQuadChirp.png', dpi=400)

# listlunit=np.asarray(listlunit)
# plt.figure()
# plt.plot(BC1Sx2,listlunit[:,0],'+')
# plt.xlabel('BC1 SX Current [A]')
# plt.ylabel('T$_{566}$ [m]')

# plt.figure()
# plt.plot(BC1Sx2,listlunit[:,1],'+')
# plt.ylabel('R$_{56}$ [m]')
# plt.xlabel('BC1 SX Current [A]')




#%%
f=h5py.File('data/'+filename+'.hdf','r')
hl=[[] for i in kesy[:]]
call=['Slice','E','Bunch','Chirp'] #Saving done in this order
for i in range(4):
    print(call[i])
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
        for j in range(len(listl)):
            hl[j].append(abs(listl[j]))

Xsave=[f[i]['X'][:] for i in kesy[:]]

# hf=h5py.File('data/1025_400UniNormThreshBCwBCM_Spreads.hdf','w')
# hl=np.asarray(hl[:-5])
# for i in range(len(hl)):
#     grp=hf.create_group('page'+str(i+1))
#     grp.create_dataset('Y',data=hl[i])
#     grp.create_dataset('X',data=Xsave[i])
    
# hf.close()
f.close()

#%% Stupid inverted function way of finding matrix elements [This was real studid, actually gets me E(t), not t(E)]
tfitl=[]
for i in range(len(maxel)):
    indx=i
    dot=listl[indx]
    maxel2=np.asarray(maxel[indx])
    dot=np.asarray(dot)
    tlpos=np.array([(-dot[1]+np.sqrt(dot[1]**2-4*dot[0]*(dot[2]-i)))/(2*dot[0]) for i in maxel2])
    
    x=np.where(np.isnan(tlpos))
    
    tlpos=np.delete(tlpos,x)
    maxel2=np.delete(maxel2,x)
    
    tfit=np.polyfit(maxel2[:]/100,tlpos[:]*1e-12*2.998e8,2)
    tfitl.append(tfit)

plt.figure()
plt.scatter(maxel2[:]/100,tlpos[:]*1e-12*2.998e8,marker='+')
plt.plot(maxel2[:]/100,tfit[0]*maxel2[:]/100**2+tfit[1]*maxel2[:]/100+tfit[2])

print(f'T_{566}={tfit[0]:.5f}, R_{56}={tfit[1]:.5f} ???')
