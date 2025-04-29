import h5py
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance_nd
from tqdm import tqdm

#Please enter your own WD
wd='C:\\Users\\johlun\\OneDrive - Lund University\\Dokument\\Python Scripts'

if os.getcwd()!=wd: #Change to relevant working directory
    os.chdir(wd)

filename='SwissPredictions_thresh'
f=h5py.File('data/'+filename+'.hdf','r') #Open the file

#Stupid thing for resorting the HDF5 keys so the indexing is correct
kesy=list(f.keys())
kesy2=[i[4:] for i in kesy]
kesy2.sort(key=int)
kesy=['page'+i for i in kesy2[:]]

#Reduce res
def rebin(arr, new_shape):
    shape = (new_shape[0], arr.shape[0] // new_shape[0],
             new_shape[1], arr.shape[1] // new_shape[1])
    return arr.reshape(shape).mean(-1).mean(1)


#Images predicted by the network
Image_Predictions=np.array([rebin(f[i]['Yp'][:], (100,100)) for i in kesy])

#Images measured by Athos TDS
Image_Truth=np.array([rebin(f[i]['Yt'][:], (100,100)) for i in kesy])

#Absolute difference between ground truth and prediction
diff=abs(Image_Truth-Image_Predictions)

f.close() #Close the file

### R^2 Calculation ###

#Flatten for numerical calculation
Ytest2=[np.matrix.flatten(i) for i in Image_Truth]
diff2=[np.matrix.flatten(i) for i in diff]

#Calculate R^2 for each image
meantrue=[i-np.mean(i) for i in Ytest2]
Rl=[1-sum(diff2[i]**2)/sum(meantrue[i]**2) for i in range(len(diff2))]

#Wasserstein Distance? Takes a long time...
Wass_Dist=np.array([wasserstein_distance_nd(Image_Predictions[i], Image_Truth[i]) for i in tqdm(range(len(Image_Predictions)))])

#Calibration factors for proper axes
#X
# pix2mmX=0.00882854
# pix2ps=360/(330)*35*pix2mmX**-1/1000

# #Y
# pix2mmY=0.0088349
# dispscrn10=3.45
# pix2perc=pix2mmY**-1*dispscrn10