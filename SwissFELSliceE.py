import h5py
import numpy as np
import os
import matplotlib.pyplot as plt

wd='C:\\Users\\johlun\\OneDrive - Lund University\\Dokument\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

filename='SwissPredictions_thresh'
f=h5py.File('data/'+filename+'.hdf','r')#20kScanLPSim

kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:]]

#X
pix2mmX=0.00882854
pix2ps=35*pix2mmX**-1 

#Y
pix2mmY=0.0088349
dispscrn10=3.45
pix2perc=pix2mmY**-1*dispscrn10

im_shape=f['page1']['Yp'][:].shape

edgex=np.linspace((-im_shape[0]/2)/pix2ps,(im_shape[0]/2)/pix2ps,im_shape[0]) #in px 858+/-125
edgey=np.linspace(-im_shape[1]/2/pix2perc,im_shape[1]/2/pix2perc,im_shape[1]) #disp =1.016 m/% -524 608

slicing=range(0,len(edgex)-5,5)

listl=[]
binl=[]
meanl1=[]

for i in kesy[:]:
    im=(f[i]['Yp'][:])[:]
    intern=[]
    internmean=[]
    for j in slicing:
        try:
            testsli=im[:,j:j+5]
            edge=edgey[:]
            bini=[np.sum(testsli,axis=1),edge]
            mean = np.average(bini[1], weights=bini[0])
            var = np.average((bini[1] - mean)**2, weights=bini[0])
            std=np.sqrt(var)
            intern.append(std)
            internmean.append(mean)
        except:
            intern.append(0)
            internmean.append(0)
    listl.append(intern)
    binl.append(bini)
    meanl1.append(internmean)
listlp=listl
meanl1p=meanl1

listl=[]
binl=[]
meanl1=[]
for i in kesy[:]:
    im=(f[i]['Yt'][:])[:]
    intern=[]
    internmean=[]
    for j in slicing:
        try:
            testsli=im[:,j:j+5]
            edge=edgey[:]
            bini=[np.sum(testsli,axis=1),edge]
            mean = np.average(bini[1], weights=bini[0])
            var = np.average((bini[1] - mean)**2, weights=bini[0])
            std=np.sqrt(var)
            intern.append(std)
            internmean.append(mean)
        except:
            intern.append(0)
            internmean.append(0)
    listl.append(intern)
    binl.append(bini)
    meanl1.append(internmean)
#%%
listl=np.asarray(listl)
meanl1=np.asarray(meanl1)
meanl=np.array([np.mean(listl[:,i]) for i in range(len(listl[0]))])
errl=np.array([np.std(listl[:,i]) for i in range(len(listl[0]))])
meanl2=np.array([np.mean(meanl1[:,i]) for i in range(len(listl[0]))])
meanl2err=np.array([np.std(meanl1[:,i]) for i in range(len(listl[0]))])

#requires setting up prediction vector
listlp=np.asarray(listlp)
meanl1p=np.asarray(meanl1p)
meanlp=np.array([np.mean(listlp[:,i]) for i in range(len(listl[0]))])
errlp=np.array([np.std(listlp[:,i]) for i in range(len(listl[0]))])
meanl2p=np.array([np.mean(meanl1p[:,i]) for i in range(len(listl[0]))])
meanl2errp=np.array([np.std(meanl1p[:,i]) for i in range(len(listl[0]))])

meandiff=np.mean(abs(meanl1)-abs(meanl1p),axis=0)
slicediff=np.mean(abs(listl)-abs(listlp),axis=0)

def plotting(meanbool,indx=0):
    x_axis_span=np.amax(np.asarray(slicing)/pix2ps*1000)
    x_axis=np.linspace(-x_axis_span/2, x_axis_span/2, len(slicing))
    if meanbool:
        alpha1=0.3
        plt.figure()
        plt.fill_between(x_axis, meanl-errl,meanl+errl,alpha=alpha1)
        plt.ylabel(r'Slice $\sigma_{E}$ [%]')
        plt.xlabel('Image slice [fs]')
        plt.plot(x_axis,meanl, label=r'Truth +/- $\sigma$')
        plt.fill_between(x_axis, meanlp-errlp,meanlp+errlp,alpha=alpha1)
        plt.plot(x_axis,meanlp,linestyle='--',label=r'Prediction +/- $\sigma$')
        plt.legend(loc='upper left')
        plt.xlim(min(x_axis),max(x_axis))
        plt.savefig('figs/SwissFELLasingPredictionSlice_bothfill.png',dpi=250)
        
        plt.figure()
        plt.fill_between(x_axis, -(meanl2-meanl2err),-(meanl2+meanl2err),alpha=alpha1)
        plt.ylabel('Mean dE/E [%]')
        plt.xlabel('Image slice [fs]')
        plt.plot(x_axis,-meanl2, label=r'Truth +/- $\sigma$')
        plt.fill_between(x_axis, -(meanl2p-meanl2errp),-(meanl2p+meanl2errp),alpha=alpha1)
        plt.plot(x_axis,-meanl2p,linestyle='--',label=r'Prediction +/- $\sigma$')
        plt.legend()
        plt.xlim(min(x_axis),max(x_axis))
        plt.savefig('figs/SwissFELLasingPredictionMean_bothfill.png',dpi=250)
    else:
        plt.figure()
        # plt.fill_between(x_axis, meanl-errl,meanl+errl,alpha=0.5)
        plt.ylabel('Slice dE/E [%]')
        plt.xlabel('Slice [fs]')
        plt.plot(x_axis,listl[indx], label=r'Truth +/- $\sigma$')
        plt.plot(x_axis,listlp[indx],linestyle='--',label='Prediction')
        plt.legend()
        # plt.savefig('figs/SwissFELLasingPredictionSlice.png',dpi=250)
        
        plt.figure()
        # plt.fill_between(x_axis, -(meanl2-meanl2err),-(meanl2+meanl2err),alpha=0.5)
        plt.ylabel('Mean dE/E [%]')
        plt.xlabel('Slice [fs]')
        plt.plot(x_axis,-meanl1[indx], label=r'Truth +/- $\sigma$')
        plt.plot(x_axis,-meanl1p[indx],linestyle='--',label='Prediction')
        plt.legend()
        # plt.savefig('figs/SwissFELLasingPredictionMean.png',dpi=250)
        
        
plotting(True)

#%%

x_axis_span=np.amax(np.asarray(slicing)/pix2ps*1000)
x_axis=np.linspace(-x_axis_span/2, x_axis_span/2, len(slicing))

plt.figure()
plt.plot(x_axis,slicediff)
plt.ylabel('MAE Slice dE/E [%]')
plt.xlabel('t [fs]')
# plt.savefig('figs/SwissFEL_MAE_SliceE.png',dpi=200, bbox_inches='tight')

plt.figure()
plt.plot(x_axis,meandiff)
plt.ylabel('MAE Mean dE/E [%]')
plt.xlabel('t [fs]')
# plt.savefig('figs/SwissFEL_MAE_MeanE.png',dpi=200)