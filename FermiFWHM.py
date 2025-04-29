# -*- coding: utf-8 -*-
"""
Created on Sun Jan 19 18:24:35 2025

@author: johlun
"""

import numpy as np
from scipy.ndimage import median_filter
import matplotlib.pyplot as plt

def FWHM(profile, perc):
    lung = len(profile)
    n_scan = profile.shape[1]
    asse = np.arange(-(lung)/2 + 1, lung/2 + 1)
    
    fwhm = []
    asse_fwhm = []
    fw20perc = []
    
    for i_scan in range(n_scan):
        inuso = profile[:, i_scan]
        
        # Smoothing with median
        ss = 3  # number of points
        inuso_smooth = median_filter(inuso,3)
                
        # mini = mean of the first 10 points in smoothed profile
        mini = np.mean(inuso_smooth[:10])
        maxi = np.max(inuso)
        imax = np.argmax(inuso)
        mezzo = (maxi + mini) / 2
        base = (maxi + mini) * perc / 100  # 20% definition
        sale = inuso[:imax]
        scende = inuso[imax:]
        
        # Compute squared differences
        
        utile = (inuso_smooth - mezzo) ** 2
        utile_base = (inuso_smooth - base) ** 2
        
        # Find zero-crossings (minima) for the useful profiles
        ini = np.argmin(utile[:imax])
        fini = np.argmin(utile[imax:])
        
        ini_base = np.argmin(utile_base[:imax])
        fini_base = np.argmin(utile_base[imax:])
        
        asse_fwhm = [asse[ini], asse[fini + imax]]
        asse_base = [asse[ini_base], asse[fini_base + imax]]
        
        meta = [mezzo, mezzo]
        meta_base = [base, base]
        
        # Plotting (optional, but commented out in original code)
        # plt.figure(2)
        # plt.plot(asse, utile, '.')
        # plt.figure(1)
        # plt.plot(asse, inuso, asse_fwhm, meta, 'r-', asse_base, meta_base, 'g-')
        # plt.pause(0.2)
        
        fwhm.append(asse_fwhm[1] - asse_fwhm[0])
        fw20perc.append(asse_base[1] - asse_base[0])
    
    return np.array(fwhm), np.array(asse_fwhm), np.array(fw20perc)

# Assuming 'profile' is the variable name in the .mat file
profile = np.array([np.sum(i, axis=0) for i in YR])
perc = 20  # Example percentage, you can change as needed

fwhm_values, asse_fwhm_values, fw20perc_values = FWHM(profile, perc)

print("FWHM values:", fwhm_values)
print("FWHM positions:", asse_fwhm_values)
print("20% Full Width values:", fw20perc_values)
