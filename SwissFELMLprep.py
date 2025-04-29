import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import median_filter, center_of_mass
from skimage import data, filters, measure, morphology

wd='C:\\Users\\johlun\\OneDrive - Lund University\\Dokument\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

def rebin(arr, new_shape):
    shape = (new_shape[0], arr.shape[0] // new_shape[0],
             new_shape[1], arr.shape[1] // new_shape[1])
    return arr.reshape(shape).mean(-1).mean(1)

cam07disp=0.5135391469451931 #m/%
cam10disp=1.016
cam07time=1.23 #1.64 #mm/ps

imsavemet=[]
Xsavemet=[]
lhmet=[]

f=h5py.File('Data/2024_10_24-20_00_03_fel_phase_daq.h5', 'r')

kesy=list(f.keys())

bpmkey=[i for i in kesy if 'BPM' in i and 'Q' not in i]
llrfkey=[i for i in kesy if 'RLLE' in i]

rawim=f['image'][0]
imnr=len(f['image'][:])
imsave=[]
Xsave=[]
maxpixel=[]
xl=[]
#NO MORE SWISSFEL FIX:

un_norm=np.array([100,2500,750,220,290,200,2e4])

for j in range(imnr): #imnr
        bpml=[]
        llrfl=[]
        for key in bpmkey:
            bpml.append(f[key][j])
        for key in llrfkey:
            llrfl.append(f[key][j])
        llrfl[1]/=un_norm[0]
        pyro1=f['S10MA01-DCDR080:LM-AG-CH1-B1'][j]/un_norm[1]
        pyro2=f['S10MA01-DCDR080:LM-AG-CH1-B2'][j]/un_norm[2]
        pyro3=f['SINBC02-DBCM410:LM-AG-CH2-B1'][j]/un_norm[3]
        pyro4=f['SINBC02-DBCM410:LM-AG-CH2-B2'][j]/un_norm[4]
        bpmsum=f['SATBD02-DBPM010:Q2'][j]/un_norm[5]
        
        # LHE=f['LH energy on und. (approx)']['GetPower_energy'][j]/un_norm[4]
        
        #IMAGE
        im=f['image'][j]
        
        #negatives left by BG sub
        x0,y0=np.where(im<0)
        for i in range(len(x0)):
            im[x0[i],y0[i]]=0
            
        #Median filter
        im=median_filter(im,size=3)
        
        threshold = filters.threshold_otsu(im)
        mask = im > threshold
        labels = measure.label(mask)
        
        props = measure.regionprops(labels, im)
        electl=[i.area*i.intensity_mean for i in props]
        try:
            index=np.argmax(electl)
            area=np.amax([i.area for i in props])
        except:
            continue
        
        #Find centroids from region props and slice around them
        x=props[index].centroid_weighted
        xl.append((int(x[0]),int(x[1])))
        
        imsize=(700,700)
        
        sliceim=im[int(xl[-1][0]-imsize[0]/2):int(xl[-1][0]+imsize[0]/2),int(xl[-1][1]-imsize[1]/2):int(xl[-1][1]+imsize[1]/2)]
        
        if sliceim.shape!=imsize:
            continue
        
        sliceim[sliceim<threshold-1500]=0.0
            
        # sliceim=rebin(im,(74,244))
        
        maxpixel.append(np.amax(sliceim))
        sliceim=sliceim/un_norm[-1]
        
        if True in np.isnan(sliceim):
            continue
        
        imsave.append(sliceim)
        Xsave.append(llrfl+bpml+[pyro1,pyro2,pyro3,pyro4,bpmsum])
        
        if len(imsave)%100==0:
            print(j)

plt.figure()
plt.imshow((imsave[-1]),cmap='gist_heat_r')
plt.colorbar()

imsavemet+=imsave
Xsavemet+=Xsave

f.close()

imsavemet=np.asarray(imsavemet)
Xsavemet=np.asarray(Xsavemet)
with h5py.File('C:\\Users\\johlun\\OneDrive - Lund University\\Dokument\\Python Scripts\\data\\SwissFELTestSet_thresh.hdf','w') as hf:
    for i in range(len(imsavemet)):
        grp=hf.create_group('page'+str(i+1))
        grp.create_dataset('Y',data=imsavemet[i])
        grp.create_dataset('X',data=Xsavemet[i])
        grp.create_dataset('norm',data=un_norm)
#%%
hist,bins=np.histogram(rawim[rawim>2],bins=1547)

plt.figure()
plt.plot(hist)
plt.grid()
