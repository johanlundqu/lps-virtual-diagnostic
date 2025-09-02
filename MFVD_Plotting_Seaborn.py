# -*- coding: utf-8 -*-
"""
Created on Thu Mar 27 12:12:57 2025

@author: johlun
"""

import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import matplotlib.colors as colors
import matplotlib.cm as cmx
import seaborn as sns

jet = cm = plt.get_cmap('YlGnBu') 
cNorm  = colors.Normalize(vmin=0, vmax=1)
scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=jet)


with h5py.File('data/MFVD_Predictions_V2.hdf','r') as f:

    keys=['1126', 'Fermi',  'SwissFEL_Xband','SwissFEL_Cbandv2']    

    Rd={i:f[i]['Rl'][:] for i in keys}
    Ypredd={i:f[i]['Yp'][:] for i in keys[:-1]}
    Ytestd={i:f[i]['Yt'][:] for i in keys[:-1]}
    Ypredd['SwissFEL_Cbandv2']=f['SwissFEL_Cbandv2']['Ypred'][:]
    Ytestd['SwissFEL_Cbandv2']=f['SwissFEL_Cbandv2']['Ytest'][:]
    pix2psd={i:f[i]['pix2ps'][()] for i in keys}
    pix2percd={i:f[i]['pix2perc'][()] for i in keys}


if np.amin(Rd['1126'])<0.: #Removing one point with bad input
    Rd['1126']=np.delete(Rd['1126'],349)
    Ypredd['1126']=np.delete(Ypredd['1126'],349, axis=0)
    Ytestd['1126']=np.delete(Ytestd['1126'],349, axis=0)

#%%

jet = cm = plt.get_cmap('YlGnBu') 
cNorm  = colors.Normalize(vmin=0, vmax=1)
scalarMap = cmx.ScalarMappable(norm=cNorm, cmap=jet)
colorVal = scalarMap.to_rgba(0.75)

# Plot styling
sns.set(style="whitegrid", font_scale=1.4)
params = {
    'font.size': 15,
    'font.family': 'Arial'
}
plt.rcParams.update(params)

# Props for annotation box
props = dict(boxstyle='round', facecolor='white', alpha=0.5)

# Data and layout
facilities = ['1126', 'Fermi', 'SwissFEL_Xband', 'SwissFEL_Cbandv2']
titles = ['(A) MAX IV', '(B) FERMI', '(C) SwissFEL - Athos', '(D) SwissFEL - Aramis']

fig, axs = plt.subplots(2, 2, figsize=(11, 11), dpi=200)
axs = axs.flatten()

for ax, key, title in zip(axs, facilities, titles):
    data = Rd[key]
    sns.histplot(data, bins=50, kde=False, ax=ax, color=colorVal)
    ax.axvline(np.median(data), color='red', linestyle='--', linewidth=2.5)
    ax.set_title(title)
    ax.set_xlabel(r"$R^2$ Score")
    ax.set_ylabel('Counts')

    # Stats box
    textstr = '\n'.join((
        rf'Total Counts = {len(data)}',
        rf'Mean = {np.mean(data):.3f}',
        rf'Median = {np.median(data):.3f}',
    ))
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
            verticalalignment='top', bbox=props)

plt.tight_layout()
plt.subplots_adjust(wspace=0.15)
plt.savefig('figs/MFVD_AllHist_V1_seaborn.png', dpi=200, bbox_inches='tight')
plt.show()


#%%
# Set Seaborn style
sns.set(style="whitegrid", font='Arial', font_scale=1.2)

dpi = 200
fig, axs = plt.subplots(2, 2, figsize=(11, 11), dpi=dpi)

# Titles and image paths
titles = ['(A) MAX IV', '(B) FERMI', '(C) SwissFEL - Athos', '(D) SwissFEL - Aramis']
image_paths = ['figs/MAX_IV_image.png', 'figs/FERMI_image.png', 'figs/SwissFEL_Athos_image.png', 'figs/SwissFEL_Aramis_image.png']
axes = [axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]]

for ax, title, img_path in zip(axes, titles, image_paths):
    # Load the image
    img = plt.imread(img_path)
    
    # Plot image
    ax.imshow(img, cmap='gray', interpolation='none')  # Grayscale for consistency
    
    # Title and other formatting
    ax.set_title(title, fontsize=14)
    ax.axis('off')  # Turn off axis
    
    # Optional: Add text annotation or stats
    ax.text(0.05, 0.95, 'Sample text or stats here', transform=ax.transAxes,
            verticalalignment='top', horizontalalignment='left', fontsize=12,
            bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.5'))

# Adjust layout
plt.tight_layout()
plt.subplots_adjust(wspace=0.2)

# Save figure
plt.savefig('figs/MFVD_Images_Seaborn.png', dpi=dpi, bbox_inches='tight')
