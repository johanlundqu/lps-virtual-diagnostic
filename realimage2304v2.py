
import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import median_filter, center_of_mass
from skimage.feature import blob_doh

wd='C:\\Users\\johlun\\Documents\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

fi=h5py.File('V://controlroom/data/20231018/TDC/1018MinuteFilltimeScan_version2.hdf', 'r')
backf=h5py.File('V://controlroom/data/20231018/TDC/Cam10Background.hdf','r')

cam07disp=0.5135391469451931 #m/%
cam10disp=1.016
cam07time=1.23 #1.64 #mm/ps

backim=backf['page1']['img'][:]
backf.close()

kesy=list(fi.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:]]
rawim=fi['page900']['img'][:]
imsave=[]
Xsave=[]

f=fi

for j in kesy[:10]:
    # for p in list(fi['page1'].keys()):
        bpml=np.array([float(k) for i in f[j]['bpm'][:,:] for k in i]) #4 to include only disp, -14 to include all bpms
        bpml=bpml/max(abs(bpml))
        ###CTs###
        bc1max=17862.196078431378 #17221.725490196077
        bc2max=16769.529411764706 #16015.176470588234
        bc1=np.sum(f[j]['bc1'][:][0])/bc1max
        bc2=np.sum(f[j]['bc2'][:][0])/bc2max
        fill=f[j]['filltime'][:]/4e-6
        im=f[j]['img'][:]-backim
        
        if f[j]['phs'][-2][0]>300:
            continue
        
        
        x0,y0=np.where(im<0)
        for i in range(len(x0)):
            im[x0[i],y0[i]]=0
            
        # x0,y0=np.where(im>800)
        # for i in range(len(x0)):
        #     im[x0[i],y0[i]]=0
            
        # centx,centy=center_of_mass(im[:,300:1000])
        # centx,centy=int(centx),int(centy)
        
        centx=np.argmax(np.sum(im[:,400:800],axis=1)) #[905:1235,430:1200]+905 #BLOB DETECTION?
        centy=np.argmax(np.sum(im[:,400:800],axis=0))+400 #[905:1235,430:1200]+430
        
        imsize=(200,600)
        sliceim=im[centx-int(imsize[0]/2):centx+int(imsize[0]/2),centy-int(imsize[1]/2):centy+int(imsize[1]/2)]#[centx-400:centx+400,centy-400:centy+400]#,centy-890:centy+608]
    
        if sliceim.shape!=imsize:
            continue
        
        # sliceim=im
        Xsave.append([(f[j]['phs'][-2][0]),(f[j]['phs'][-1][0])]+list(bpml)+[bc1,bc2]+list(fill))
        sliceim=median_filter(sliceim,size=3) #13
        sliceim=sliceim/np.amax(sliceim)
        if True in np.isnan(sliceim):
            continue
        imsave.append(sliceim)
        
        
        if len(imsave)%100==0:
            print(j)
# plt.figure()
# plt.imshow(np.rot90(imsave[3]),vmax=0.3)
# plt.scatter(200,centy,marker='+',color='r')

# with h5py.File('C:\\Users\\johlun\\Documents\\Python Scripts\\data\\0904_1018FilltimeScanSmallFilter.hdf','w') as hf:
#     for i in range(len(imsave)):
#         grp=hf.create_group('page'+str(i+1))
#         grp.create_dataset('Y',data=imsave[i])
#         grp.create_dataset('X',data=Xsave[i])
plt.figure()
plt.imshow(np.rot90(imsave[0]),cmap='gist_heat_r')
plt.colorbar()
fi.close()
f.close()
#%%
hist,bins=np.histogram(rawim[rawim>2],bins=1547)
histb,binsb=np.histogram(backim[backim>2],bins=1547)

plt.figure()
plt.plot(histb)
plt.plot(hist)
plt.grid()