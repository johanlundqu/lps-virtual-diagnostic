import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import median_filter, center_of_mass
from skimage import data, filters, measure, morphology

wd='C:\\Users\\johlun\\Documents\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

fi=h5py.File('V://controlroom/data/20241126/1126DataUnwrapped.hdf', 'r')
backf=h5py.File('V://controlroom/data/20241024/Scrn10Backg.hdf','r')

cam07disp=0.5135391469451931 #m/%
cam10disp=1.016
cam07time=1.23 #1.64 #mm/ps

backim=backf['page1']['img'][:]
backf.close()

kesy=list(fi.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:]]
rawim=fi[kesy[0]]['img'][:]
imsave=[]
Xsave=[]
maxpixel=[]
xl=[]
f=fi

un_norm=np.array([360,360,300]+[5e6]*100+[17862.196078431378,16769.529411764706]+[4e-6,4.,1000])

for j in kesy[:]:

        #INPUT VECTOR
        bpml=np.array([float(k) for i in f[j]['bpm'][:,:] for k in i]) #4 to include only disp, -14 to include all bpms
        bpml=bpml/un_norm[-6]
        ###CTs###
        bc1=np.sum(f[j]['bc1'][:][0])/un_norm[-5]
        bc2=np.sum(f[j]['bc2'][:][0])/un_norm[-4]
        fill=f[j]['filltime'][:]/un_norm[-3]
        bcm=np.sum(f[j]['bcm_osc'][:])/un_norm[2]
        try:
            horn=np.amax(f[j]['horn'][:])/un_norm[-2]
        except:
            e=1
            
        if f[j]['phs'][-2][0]>300:
            continue
        
        #IMAGE
        #Background subtraction
        im=f[j]['img'][:]-backim
        

        #negatives left by BG sub
        im[im<0]=0
            
        #Median filter
        im=median_filter(im,size=3)
        implt=im
        
        #Threshold using Otsu's method
        threshold = filters.threshold_otsu(im)
        mask = im > threshold
        labels = measure.label(mask)
        
        #ROI detection using the threshold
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
        
        imsize=(650,650)
        
        sliceim=im[int(xl[-1][0]-imsize[0]/2):int(xl[-1][0]+imsize[0]/2),int(xl[-1][1]-imsize[1]/2):int(xl[-1][1]+imsize[1]/2)]
        
        if sliceim.shape!=imsize:
            continue
        
        #Zero background based on the threshold
        sliceim[sliceim<threshold]=0
            
        maxpixel.append(np.amax(sliceim))
        sliceim=sliceim/un_norm[-1]
        
        if True in np.isnan(sliceim):
            continue
        
        imsave.append(sliceim)
        Xsave.append([(f[j]['phs'][-2][0])/un_norm[0],(f[j]['phs'][-1][0])/un_norm[1],bcm]+list(bpml)+[bc1,bc2]+list(fill)+[horn])
        
        if len(imsave)%100==0:
            print(j)


plt.figure()
plt.imshow(np.rot90(imsave[-1]),cmap='gist_heat_r')
plt.colorbar()
# plt.scatter(xl[-1][0],xl[-1][1])
# plt.vlines([int(xl[-1][0]-imsize[0]/2),int(xl[-1][0]+imsize[0]/2)], xl[-1][1]-imsize[1]/2, xl[-1][1]+imsize[1]/2)
# plt.hlines([int(xl[-1][1]-imsize[1]/2),int(xl[-1][1]+imsize[1]/2)], xl[-1][0]-imsize[0]/2, xl[-1][0]+imsize[0]/2)

# plt.savefig('Figs/SliceIMG1018.png',dpi=250,bbox_inches='tight')
fi.close()
f.close()
#%%
hist,bins=np.histogram(rawim[rawim>2],bins=1547)
histb,binsb=np.histogram(backim[backim>2],bins=1547)

plt.figure()
plt.plot(histb)
plt.plot(hist)
plt.grid()
#%%
# imsave_p1=imsave
# Xsave_p1=Xsave

# imsave=imsave_p1+imsave
# Xsave=Xsave_p1+Xsave

with h5py.File('C:\\Users\\johlun\\OneDrive - Lund University\\Dokument\\Python Scripts\\data\\1126_9000Data.hdf','w') as hf:
    for i in range(len(imsave)):
        grp=hf.create_group('page'+str(i+1))
        grp.create_dataset('Y',data=imsave[i])
        grp.create_dataset('X',data=Xsave[i])
        grp.create_dataset('norm',data=un_norm)
