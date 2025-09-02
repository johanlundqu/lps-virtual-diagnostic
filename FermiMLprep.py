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

datapath='Data/FERMI_LH_SCANS/'

files=[i for i in os.listdir(datapath)]
imsavemet=[]
Xsavemet=[]
lhmet=[]

for file in files[:1]:
    fr=h5py.File(datapath+file, 'r')
    
    kesy=list(fr['real time'].keys())
    f=fr['real time']
    bpmkey=[i for i in kesy if 'BPM' in i]
    llrfkey=[i for i in kesy if 'LLRF' in i]
    
    rawim=f['CCD in DBD']['GetImage8'][:,:,0]
    imnr=len(f['Actuator: LH attenuator']['UserPosition'][:,0])
    imsave=[]
    Xsave=[]
    maxpixel=[]
    xl=[]
    
    un_norm=np.array([2,500,200,2e6,9e-6,150])
    
    for j in range(2): #imnr
            bpml=[]
            llrfl=[]
            for key in bpmkey:
                bpmi=[f[key][i][j,0]/un_norm[0] for i in ['GetHorPos','GetVerPos']]
                bpml+=bpmi
            for key in llrfkey:
                llrfi=[f[key][i][j,0]/un_norm[1] for i in ['Getphase_cav','Getamp_cav']]
                llrfl+=llrfi
            bam=f['BAM in BC1']['GetArrival'][j]/un_norm[2]
            pyro=f['Pyro BC1']['GetBunchLength'][j]/un_norm[3]
            LHE=f['LH energy on und. (approx)']['GetPower_energy'][j]/un_norm[4]
            
            #IMAGE
            im=f['CCD in DBD']['GetImage8'][:,:,j]
            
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
            
            imsize=(230,320)
            
            sliceim=im[int(xl[-1][0]-imsize[0]/2):int(xl[-1][0]+imsize[0]/2),int(xl[-1][1]-imsize[1]/2):int(xl[-1][1]+imsize[1]/2)]
            
            if sliceim.shape!=imsize:
                continue
            
            x0,y0=np.where(sliceim<threshold-30)
            for i in range(len(x0)):
                sliceim[x0[i],y0[i]]=0
                
            # sliceim=rebin(im,(74,244))
            
            maxpixel.append(np.amax(sliceim))
            sliceim=sliceim/un_norm[-1]
            
            if True in np.isnan(sliceim):
                continue
            
            imsave.append(sliceim)
            Xsave.append(llrfl+bpml+list(bam)+list(pyro)+list(LHE))
            
            if len(imsave)%100==0:
                print(j)
    
    plt.figure()
    plt.imshow(np.rot90(imsave[-1]),cmap='gist_heat_r')
    plt.colorbar()
    # plt.savefig('figs/fermisliced.png',dpi=200)
    
    imsavemet+=imsave
    Xsavemet+=Xsave
    
    fr.close()
    
imsavemet=np.asarray(imsavemet)
Xsavemet=np.asarray(Xsavemet)
# with h5py.File('C:\\Users\\johlun\\Documents\\Python Scripts\\data\\FermiLHSCANS_11GEV.hdf','w') as hf:
#     for i in range(len(imsavemet)):
#         grp=hf.create_group('page'+str(i+1))
#         grp.create_dataset('Y',data=imsavemet[i])
#         grp.create_dataset('X',data=Xsavemet[i])
#         grp.create_dataset('norm',data=un_norm)
#%%
hist,bins=np.histogram(rawim[rawim>2],bins=1547)

plt.figure()
plt.plot(hist)
plt.grid()
