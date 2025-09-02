# -*- coding: utf-8 -*-
"""
Created on Thu May  8 11:37:34 2025

@author: johlun
"""

import h5py
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

norm = True
file_path = 'data/MFVD_BParams.hdf'
keys = ['1126', 'Fermi', 'SwissFEL_XBand', 'SwissFEL_CBand']

Ypredd = {}
Ytestd = {}

with h5py.File(file_path, 'r') as f:
    for fac in keys:
        Ypred = f[fac]['Ypred'][:]
        Ytest = f[fac]['Ytest'][:]
        norms = f[fac]['norm'][:]

        if norm:
            Ypred = Ypred / norms
            Ytest = Ytest / norms

        Ypredd[fac] = Ypred
        Ytestd[fac] = Ytest

        # Keep unnormalized for histograms
        YpreddH = {i: f[i]['Ypred'][:] for i in keys}
        YtestdH = {i: f[i]['Ytest'][:] for i in keys}

#%%
sns.set(style="whitegrid",font_scale=1.3)
dpi = 200
fig, axes = plt.subplots(2, 2, figsize=(11, 11), dpi=dpi)

param_names = ['Slice Energy Spread', 'Full Energy Spread', 'Bunch Length', 'Chirp']
plotstuff={
    '1126':['MAX IV', '#1f77b4', '+'], #, , , 
    'Fermi':['FERMI', '#ff7f0e', '*'],
    'SwissFEL_XBand':['SwissFEL - Athos', '#2ca02c', '.'],
    'SwissFEL_CBand':['SwissFEL - Aramis', '#d62728', '^']}

for i, param in enumerate(param_names):
    ax = axes[i // 2, i % 2]
    for fac in keys:        
        if fac == '1126':
            line = np.linspace(min(Ytestd[fac][:, i]), max(Ytestd[fac][:, i])+0.05, 100)
            ax.plot(line, line, 'k--')
        
        sns.scatterplot(
            x=Ytestd[fac][:, i],
            y=Ypredd[fac][:, i],
            label=plotstuff[fac][0] if i == 0 else "",
            ax=ax,
            color=plotstuff[fac][1],
            s=40,
            alpha=0.6,
            markers=plotstuff[fac][2]
        )


    ax.set_title(param)
    ax.set_xlabel("Truth")
    ax.set_ylabel("Prediction")
    if i == 0:
        ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig("figs/MFVD_CorrelationPlots_Seaborn.png", dpi=dpi)
plt.show()
#%%
fig, axes = plt.subplots(2, 2, figsize=(11, 11), dpi=dpi)
props = dict(boxstyle='round', facecolor='none', alpha=0.5)
offset = 0

for i, param in enumerate(param_names):
    ax = axes[i // 2, i % 2]
    for fac in keys:
        diff = Ytestd[fac][:, i] - Ypredd[fac][:, i]
        diffH = YtestdH[fac][:, i] - YpreddH[fac][:, i]
        rmse = np.sqrt(np.mean(diffH**2))
        label = plotstuff[fac][0]
        color = plotstuff[fac][1]

        sns.histplot(diff, bins=50, kde=False, ax=ax, label=label if i == 0 else "", color=color, stat="count", element="step", fill=False)
        text = f"$\sigma$ = {rmse*1000:.1f} fs" if i == 2 else f"$\sigma$ = {rmse:.4f}"
        ax.text(0.05, 0.95 - offset, text, transform=ax.transAxes,
                verticalalignment='top', fontsize=11, bbox=props, color=color)
        offset += 0.04
        
    ax.set_title(param + " Error")
    ax.set_xlabel("Error")
    ax.set_ylabel("Count")
    if i == 0:
        ax.legend(fontsize=11)
    offset = 0.0


plt.tight_layout()
plt.savefig("figs/MFVD_ErrorHistograms_Seaborn.png", dpi=dpi)
plt.show()

