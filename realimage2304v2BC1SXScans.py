
import h5py
import numpy as np
import matplotlib.pyplot as plt
import os

wd='C:\\Users\\johlun\\Documents\\Python Scripts'

if os.getcwd()!=wd:
    os.chdir(wd)

fi=h5py.File('V:/controlroom/data/20231018/TDC/BC1SXScanScrn10K02OnCrest.hdf', 'r')
backf=h5py.File('V:/controlroom/data/20231018/TDC/Cam10Background.hdf','r')

cam07disp=0.5135391469451931 #m/%
cam10disp=1.016
cam07time=1.23 #1.64 #mm/ps

backim=backf['page1']['img'][:]
backf.close()

kesy=list(fi.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:]]

imsave=[]
Xsave=[]

f=fi

for j in kesy[:]:
    for p in list(fi['page1'].keys()):
        bpml=np.array([float(k) for i in f[j][p]['bpm'][:,:] for k in i]) #4 to include only disp, -14 to include all bpms
        bpml=bpml/max(abs(bpml))
        ###CTs###
        bc1max=17862.196078431378 #17221.725490196077
        bc2max=16769.529411764706 #16015.176470588234
        bc1=np.sum(f[j][p]['bc1'][:][0])/bc1max
        bc2=np.sum(f[j][p]['bc2'][:][0])/bc2max
        # fill=f[j][p]['filltime'][:]/4e-6
        im=f[j][p]['img'][:]-backim
        
        x0,y0=np.where(im<0)
        for i in range(len(x0)):
            im[x0[i],y0[i]]=0
            
        # x0,y0=np.where(im>800)
        # for i in range(len(x0)):
        #     im[x0[i],y0[i]]=0
            
        centx=np.argmax(np.sum(im[:,400:800],axis=1)) #[905:1235,430:1200]+905
        centy=np.argmax(np.sum(im[:,400:800],axis=0))+400 #[905:1235,430:1200]+430
        
        
        sliceim=im[centx-200:centx+200,:]#[centx-400:centx+400,centy-400:centy+400]#,centy-890:centy+608]
    
        # if sliceim.shape!=(200,1216):
        #     continue
        
        Xsave.append([(f[j][p]['phs'][-2][0]),(f[j][p]['phs'][-1][0])]+list(bpml)+[bc1,bc2])#+list(fill))
        imsave.append(sliceim)#/np.amax(sliceim))
    # if len(imsave)%10==0:
    # plt.figure()
    # plt.imshow(np.rot90(sliceim))
    # plt.scatter(centx-400,centy,marker='+',color='r')

# with h5py.File('C:\\Users\\johlun\\Documents\\Python Scripts\\data\\1018BC1SXScanClean.hdf','w') as hf:
#     for i in range(len(imsave)):
#         grp=hf.create_group('page'+str(i+1))
#         grp.create_dataset('Y',data=imsave[i])
#         grp.create_dataset('X',data=Xsave[i])
fi.close()
f.close()