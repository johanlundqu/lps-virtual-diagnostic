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

props = dict(boxstyle='round', facecolor='white', alpha=0.5)

colorVal = scalarMap.to_rgba(0.75)

fig,axs=plt.subplots(2,2, figsize=(11,11))

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 13

ax1,ax2,ax3,ax4=axs[0,0],axs[0,1],axs[1,0],axs[1,1]
Rd_keys=list(Rd.keys())


hist=ax1.hist(Rd['1126'],bins=50,color=colorVal)
hist1=hist
ax1.vlines(np.median(Rd['1126'])+0.005,0,np.amax(hist[0]),colors='r',linestyle='--', linewidth=2.5) #Moved the line to represent real sample I took to avoid etchings
ax1.set_title('(A) MAX IV')
ax1.set_ylabel('Counts')
# ax1.set_xlim(0.5,1)

textstr = '\n'.join((
    r'Total Counts=%i' % (len(Rd['1126']), ),
    r'Mean=%.3f' % (np.mean(Rd['1126']), ),
    r'Median=%.3f' % (np.median(Rd['1126']), )))

ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=14,
        verticalalignment='top', bbox=props)


hist=ax2.hist(Rd['Fermi'],bins=50,color=colorVal)
hist2=hist
ax2.vlines(np.median(Rd['Fermi']),0,np.amax(hist[0]),colors='r',linestyle='--', linewidth=2.5)
ax2.set_title('(B) FERMI')
# ax2.set_xlim(0.5,1)

textstr = '\n'.join((
    r'Total Counts=%i' % (len(Rd['Fermi']), ),
    r'Mean=%.3f' % (np.mean(Rd['Fermi']), ),
    r'Median=%.3f' % (np.median(Rd['Fermi']), )))

ax2.text(0.05, 0.95, textstr, transform=ax2.transAxes, fontsize=14,
        verticalalignment='top', bbox=props)

hist=ax3.hist(Rd['SwissFEL_Xband'],bins=50,color=colorVal)
hist3=hist
ax3.vlines(np.median(Rd['SwissFEL_Xband']),0,np.amax(hist[0]),colors='r',linestyle='--', linewidth=2.5)
ax3.set_title('(C) SwissFEL - Athos')
ax3.set_ylabel('Counts')
ax3.set_xlabel(r"$R^2$ Score")

textstr = '\n'.join((
    r'Total Counts=%i' % (len(Rd['SwissFEL_Xband']), ),
    r'Mean=%.3f' % (np.mean(Rd['SwissFEL_Xband']), ),
    r'Median=%.3f' % (np.median(Rd['SwissFEL_Xband']), )))

ax3.text(0.05, 0.95, textstr, transform=ax3.transAxes, fontsize=14,
        verticalalignment='top', bbox=props)

hist=ax4.hist(Rd['SwissFEL_Cbandv2'],bins=50,color=colorVal)
hist4=hist
ax4.vlines(np.median(Rd['SwissFEL_Cbandv2']),0,np.amax(hist[0]),colors='r',linestyle='--', linewidth=2.5)
ax4.set_title('(D) SwissFEL - Aramis')
ax4.set_xlabel(r"$R^2$ Score")

textstr = '\n'.join((
    r'Total Counts=%i' % (len(Rd['SwissFEL_Cbandv2']), ),
    r'Mean=%.3f' % (np.mean(Rd['SwissFEL_Cbandv2']), ),
    r'Median=%.3f' % (np.median(Rd['SwissFEL_Cbandv2']), )))

ax4.text(0.05, 0.95, textstr, transform=ax4.transAxes, fontsize=14,
        verticalalignment='top', bbox=props)
plt.subplots_adjust(wspace=0.1)
# plt.savefig('figs/MFVD_AllHist_V1.png', dpi=200, bbox_inches='tight')

#%%
def pad_image(img, target_size, fill_color=0):
    img=Image.fromarray(img)
    delta_w= target_size[0] - img.height
    delta_h = target_size[1] - img.width
    padding = (delta_w//2,delta_w//2,delta_w-delta_w//2,delta_h-delta_h//2)
    return np.array(ImageOps.expand(img,padding,fill_color))

plt.imshow(pad_image(Ypredd['SwissFEL_Xband'][0],(650,650)))
#%%
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 10

def plotim(save='', yprofamp=3, xprofamp=3, order=(0,1)):

    Facility='1126'
    
    yprofamp=5.75
    xprofamp=5.75
    
    i=np.argsort(Rd[Facility])[len(Rd[Facility])//2]-3

    
    order=(1,0)
    if order[0]==0:
        Ypim=(Ypredd[Facility][i])
        Yim=(Ytestd[Facility][i])
    else:
        Ypim=np.rot90(Ypredd[Facility][i])
        Yim=np.rot90(Ytestd[Facility][i])
    
    im_shape=Ypim.shape
    pix2perc=pix2percd[Facility]
    pix2ps=pix2psd[Facility]/1000
    
    if order[0]==0:
        yticks=np.array([0,im_shape[order[0]]/2,im_shape[order[0]]-10])
        ylab=np.round(np.array([-im_shape[order[0]]/2,0,im_shape[order[0]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[1]]/2,im_shape[order[1]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[1]]/2,0,im_shape[order[1]]/2])/pix2ps,1)
        
    else:
        yticks=np.array([0,im_shape[order[1]]/4,im_shape[order[1]]/2,3*im_shape[order[1]]/4,im_shape[order[1]]-10])
        ylab=np.round(np.array([-im_shape[order[1]]/2,-im_shape[order[1]]/4,0,im_shape[order[1]]/4,im_shape[order[1]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[0]]/2,im_shape[order[0]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[0]]/2,0,im_shape[order[0]]/2])/pix2ps,1)


    # gridspec = dict(hspace=0.0, height_ratios=[1, 1],wspace=0.0,width_ratios=[1,1,1,1])

    fig,[[ax1,ax2,ax3,ax4],[ax5,ax6,ax7,ax8]]=plt.subplots(2,4, figsize=(10,5.5), constrained_layout=True)#,gridspec_kw=gridspec)
    fig.tight_layout()
    plt.subplots_adjust(wspace=0.2,hspace=0.35)

    #fig.suptitle('TDC Results '+str(i),y=0.8)
    
    ax1.imshow(Ypim,vmin=0,vmax=max(np.matrix.flatten(Ytestd[Facility][i])),cmap='YlGnBu')
    ax1.set_title('Prediction')
    ax1.set_ylabel('$\Delta$E/E [%]')
    ax1.plot(len(Ypim)-np.sum(Ypim,axis=0)*xprofamp-1,color=colorVal)
    ax1.plot(np.sum(Ypim,axis=1)*yprofamp, range(len(Ypim)),color=colorVal)
    ax1.set_yticks(yticks) 
    ax1.set_yticklabels(ylab) 
    ax1.set_xticks(xticks)
    ax1.set_xticklabels(xlab)
    ax1.text(-150.05,-75.1,'(A) MAX IV')
    
    ax2.imshow(Yim,vmin=0,vmax=max(np.matrix.flatten(Ytestd[Facility][i])),cmap='YlGnBu')
    ax2.plot(len(Ypim)-(np.sum(Yim,axis=0))*xprofamp-1,color=colorVal)
    ax2.plot(np.sum(Yim,axis=1)*yprofamp, range(len(Ypim)),color=colorVal)
    ax2.set_title('Measured')
    # ax2.set_xlabel('t [fs]')
    ax2.set_xticks(xticks)
    ax2.set_xticklabels(xlab)
    ax2.set_yticklabels('')
    
    rect = plt.Rectangle(
        # (lower-left corner), width, height
        (0.02, 0.5), 100.97, 100.49, fill=False, color="k", lw=2, 
        zorder=1000, transform=fig.transFigure, figure=fig)
        
    Facility='Fermi'
    
    yprofamp=0.75
    xprofamp=0.75
    
    i=np.argsort(Rd[Facility])[len(Rd[Facility])//2]
    
    order=(1,0)
    if order[0]==0:
        Ypim=(Ypredd[Facility][i])
        Yim=(Ytestd[Facility][i])
    else:
        Ypim=np.rot90(Ypredd[Facility][i])
        Yim=np.rot90(Ytestd[Facility][i])
    
    im_shape=Ypim.shape
    pix2perc=pix2percd[Facility]
    pix2ps=pix2psd[Facility]/1000
    
    if order[0]==0:
        yticks=np.array([0,im_shape[order[0]]/2,im_shape[order[0]]-10])
        ylab=np.round(np.array([-im_shape[order[0]]/2,0,im_shape[order[0]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[1]]/2,im_shape[order[1]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[1]]/2,0,im_shape[order[1]]/2])/pix2ps,1)
        
    else:
        yticks=np.array([0,im_shape[order[1]]/4,im_shape[order[1]]/2,3*im_shape[order[1]]/4,im_shape[order[1]]-10])
        ylab=np.round(np.array([-im_shape[order[1]]/2,-im_shape[order[1]]/4,0,im_shape[order[1]]/4,im_shape[order[1]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[0]]/2,im_shape[order[0]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[0]]/2,0,im_shape[order[0]]/2])/pix2ps,1)

    ax3.imshow(Ypim,vmin=0,vmax=max(np.matrix.flatten(Ytestd[Facility][i])),cmap='YlGnBu')
    ax3.set_title('Prediction')
    # ax3.set_ylabel('$\Delta$E/E [%]')
    ax3.plot(len(Ypim)-np.sum(Ypim,axis=0)*xprofamp-1,color=colorVal)
    ax3.plot(np.sum(Ypim,axis=1)*yprofamp, range(len(Ypim)),color=colorVal)
    ax3.set_yticks(yticks) 
    ax3.set_yticklabels(ylab) 
    ax3.set_xticks(xticks)
    ax3.set_xticklabels(xlab)
    ax3.text(-75.05,-30.1,'(B) FERMI')

    ax4.imshow(Yim,vmin=0,vmax=max(np.matrix.flatten(Ytestd[Facility][i])),cmap='YlGnBu')
    ax4.plot(len(Ypim)-(np.sum(Yim,axis=0))*xprofamp-1,color=colorVal)
    ax4.plot(np.sum(Yim,axis=1)*yprofamp, range(len(Ypim)),color=colorVal)
    ax4.set_title('Measured')
    # ax4.set_xlabel('t [fs]')
    ax4.set_xticks(xticks)
    ax4.set_xticklabels(xlab)
    ax4.set_yticklabels('')

    
    Facility='SwissFEL_Xband'
    
    yprofamp=0.75
    xprofamp=0.75
    
    i=np.argsort(Rd[Facility])[len(Rd[Facility])//2]
    
    order=(0,1)
    if order[0]==0:
        Ypim=(Ypredd[Facility][i])
        Yim=(Ytestd[Facility][i])
    else:
        Ypim=np.rot90(Ypredd[Facility][i])
        Yim=np.rot90(Ytestd[Facility][i])
    
    im_shape=Ypim.shape
    pix2perc=pix2percd[Facility]
    pix2ps=pix2psd[Facility]
    
    if order[0]==0:
        yticks=np.array([0,im_shape[order[0]]/2,im_shape[order[0]]-10])
        ylab=np.round(np.array([-im_shape[order[0]]/2,0,im_shape[order[0]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[1]]/2,im_shape[order[1]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[1]]/2,0,im_shape[order[1]]/2])/pix2ps,1)
        
    else:
        yticks=np.array([0,im_shape[order[0]]/4,im_shape[order[0]]/2,3*im_shape[order[0]]/4,im_shape[order[0]]-10])
        ylab=np.round(np.array([-im_shape[order[0]]/2,-im_shape[order[0]]/4,0,im_shape[order[0]]/4,im_shape[order[0]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[1]]/2,im_shape[order[1]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[1]]/2,0,im_shape[order[1]]/2])/pix2ps,1)

    ax5.imshow(Ypim,vmin=0,vmax=max(np.matrix.flatten(Ytestd[Facility][i])),cmap='YlGnBu')
    ax5.set_title('Prediction')
    ax5.set_ylabel('$\Delta$E/E [%]')
    ax5.plot(len(Ypim)-np.sum(Ypim,axis=0)*xprofamp-1,color=colorVal)
    ax5.plot(np.sum(Ypim,axis=1)*yprofamp, range(len(Ypim)),color=colorVal)
    ax5.set_xlabel('t [fs]')
    ax5.set_yticks(yticks) 
    ax5.set_yticklabels(ylab) 
    ax5.set_xticks(xticks)
    ax5.set_xticklabels(xlab)
    ax5.text(-150.05,-95.1,'(C) SwissFEL - Athos')

    ax6.imshow(Yim,vmin=0,vmax=max(np.matrix.flatten(Ytestd[Facility][i])),cmap='YlGnBu')
    ax6.plot(len(Ypim)-(np.sum(Yim,axis=0))*xprofamp-1,color=colorVal)
    ax6.plot(np.sum(Yim,axis=1)*yprofamp, range(len(Ypim)),color=colorVal)
    ax6.set_title('Measured')
    ax6.set_xlabel('t [fs]')
    ax6.set_xticks(xticks)
    ax6.set_xticklabels(xlab)
    ax6.set_yticklabels('')

    
    Facility='SwissFEL_Cbandv2'
    
    i=np.argsort(Rd[Facility])[len(Rd[Facility])//2]
    
    yprofamp=0.75
    xprofamp=0.75
    
    order=(1,0)
    if order[0]==0:
        Ypim=(Ypredd[Facility][i])
        Yim=(Ytestd[Facility][i])
    else:
        Ypim=np.rot90(Ypredd[Facility][i])
        Yim=np.rot90(Ytestd[Facility][i])
    
    im_shape=Ypim.shape
    pix2perc=pix2percd[Facility]
    pix2ps=pix2psd[Facility]
    
    if order[0]==0:
        yticks=np.array([0,im_shape[order[0]]/2,im_shape[order[0]]-10])
        ylab=np.round(np.array([-im_shape[order[0]]/2,0,im_shape[order[0]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[1]]/2,im_shape[order[1]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[1]]/2,0,im_shape[order[1]]/2])/pix2ps,1)
        
    else:
        yticks=np.array([0,im_shape[order[1]]/4,im_shape[order[1]]/2,3*im_shape[order[1]]/4,im_shape[order[1]]-10])
        ylab=np.round(np.array([-im_shape[order[1]]/2,-im_shape[order[1]]/4,0,im_shape[order[1]]/4,im_shape[order[1]]/2-5])/pix2perc,2)
        xticks=np.array([0,im_shape[order[0]]/2,im_shape[order[0]]])#range(0,im_shape[0],int(im_shape[0]/3))
        xlab=np.round(np.array([-im_shape[order[0]]/2,0,im_shape[order[0]]/2])/pix2ps,1)
    
    ax7.imshow(Ypim,vmin=0,vmax=max(np.matrix.flatten(Ytestd[Facility][i])),cmap='YlGnBu')
    ax7.set_title('Prediction')
    # ax7.set_ylabel('$\Delta$E/E [%]')
    ax7.plot(len(Ypim)-np.sum(Ypim,axis=0)*xprofamp-1,color=colorVal)
    ax7.plot(np.sum(Ypim,axis=1)*yprofamp, range(len(Ypim)),color=colorVal)
    ax7.set_yticks(yticks) 
    ax7.set_yticklabels(ylab) 
    ax7.set_xticks(xticks)
    ax7.set_xticklabels(xlab)
    ax7.set_xlabel('t [fs]')
    ax7.text(-150.05,-75.1,'(D) SwissFEL - Aramis')

    
    ax8.imshow(Yim,vmin=0,vmax=max(np.matrix.flatten(Ytestd[Facility][i])),cmap='YlGnBu', interpolation='none')
    ax8.plot(len(Ypim)-(np.sum(Yim,axis=0))*xprofamp-1,color=colorVal)
    ax8.plot(np.sum(Yim,axis=1)*yprofamp, range(len(Ypim)),color=colorVal)
    ax8.set_title('Measured')
    ax8.set_xlabel('t [fs]')
    ax8.set_xticks(xticks)
    ax8.set_xticklabels(xlab)
    ax8.set_yticklabels('')

    if len(save)>0:
        plt.savefig('Figs/'+str(save),dpi=400,bbox_inches='tight')
    plt.subplots_adjust(hspace=0.5)
        
plotim(save='MFVD_AllLPS_Median_V1')
