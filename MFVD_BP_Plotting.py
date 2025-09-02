import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

norm=True
with h5py.File('data/MFVD_BParams.hdf','r') as f:

    keys=['1126', 'Fermi',  'SwissFEL_XBand','SwissFEL_CBand']    

    if norm:
        Ypredd={}
        Ytestd={}
        normd={}
        for fac in keys:
            
            Ypred=f[fac]['Ypred'][:]
            Ytest=f[fac]['Ytest'][:]
            norms=f[fac]['norm'][:]
            
            normd[fac]=[np.amax(abs(Ytest[:,i])) for i in range(4)]
            
            Ypred[:,0]=Ypred[:,0]/np.amax(abs(Ytest[:,0]))#norms[0]
            Ypred[:,1]=Ypred[:,1]/np.amax(abs(Ytest[:,1]))#norms[0]
            Ypred[:,2]=Ypred[:,2]/np.amax(abs(Ytest[:,2]))#norms[0]
            Ypred[:,3]=Ypred[:,3]/np.amax(abs(Ytest[:,3]))#norms[0]
            
            Ytest[:,0]=Ytest[:,0]/np.amax(abs(Ytest[:,0]))#norms[0]
            Ytest[:,1]=Ytest[:,1]/np.amax(abs(Ytest[:,1]))#norms[0]
            Ytest[:,2]=Ytest[:,2]/np.amax(abs(Ytest[:,2]))#norms[0]
            Ytest[:,3]=Ytest[:,3]/np.amax(abs(Ytest[:,3]))#norms[0]
            
            Ypredd[fac]=Ypred
            Ytestd[fac]=Ytest
            
            YpreddH={i:f[i]['Ypred'][:] for i in keys}
            YtestdH={i:f[i]['Ytest'][:] for i in keys}
    else:
        Ypredd={i:f[i]['Ypred'][:] for i in keys}
        Ytestd={i:f[i]['Ytest'][:] for i in keys}
    
    
#Recalibrating normd for SwissFEL

for i in [0,1,3]:
    normd['SwissFEL_XBand'][i]=normd['SwissFEL_XBand'][i]*3.45/1.77
    normd['SwissFEL_CBand'][i]=normd['SwissFEL_CBand'][i]*1.15/8.78
    
    YpreddH['SwissFEL_XBand'][i]=YpreddH['SwissFEL_XBand'][i]*3.45/1.77
    YpreddH['SwissFEL_CBand'][i]=YpreddH['SwissFEL_CBand'][i]*1.15/8.78
    YtestdH['SwissFEL_XBand'][i]=YtestdH['SwissFEL_XBand'][i]*3.45/1.77
    YtestdH['SwissFEL_CBand'][i]=YtestdH['SwissFEL_CBand'][i]*1.15/8.78
#%%

dpi=200
# title_size=15

fig,((ax1,ax2),(ax3,ax4))=plt.subplots(2,2,figsize=(11, 11),dpi=dpi)

params = {
    # 'axes.labelsize': 12,
    # 'axes.titlesize':15,
    # 'xtick.labelsize':12,
    # 'ytick.labelsize':12,
    # 'mathtext.labelsize':10,
    'axes.titlepad': 1,
    'axes.labelpad': 1,
    'font.size': 15,
    'font.family': 'Arial'
}

props=dict(boxstyle='round', facecolor='white', alpha=0.8,zorder=-1)

plt.rcParams.update(params)

plotstuff={
    '1126':['MAX IV', '#1f77b4', '+'], #, , , 
    'Fermi':['FERMI', '#ff7f0e', '*'],
    'SwissFEL_XBand':['SwissFEL - Athos', '#2ca02c', '.'],
    'SwissFEL_CBand':['SwissFEL - Aramis', '#d62728', '^']}



Facility='SwissFEL_XBand'
offset=0.0
for Facility in keys:
    
    line=np.linspace(np.amin(Ytestd[Facility][:,0]),np.amax(Ytestd[Facility][:,0]),100)
    ax1.grid(True)
    if Facility=='1126':
        ax1.plot(line,line,linestyle='--',color='black')
    x1=ax1.scatter(Ytestd[Facility][:,0],Ypredd[Facility][:,0],marker=plotstuff[Facility][-1],label=plotstuff[Facility][0])# ,c=Xtest[:,-2])
    ax1.legend(fontsize=12)
    if norm:
        ax1.set_xlabel('Truth') 
        ax1.set_ylabel('Prediction') 
        ax1.text(0.67,0.25-offset,f"Max = {normd[Facility][0]:.3f}%",verticalalignment='bottom',transform=ax1.transAxes,bbox=props, color=plotstuff[Facility][-2],fontsize=13)
    else:
        ax1.set_xlabel('Truth [%]') 
        ax1.set_ylabel('Prediction [%]') 
    ax1.set_title('Slice Energy Spread')#,fontsize=title_size)
    
    
    line=np.linspace(np.amin(Ytestd[Facility][:,1]),np.amax(Ytestd[Facility][:,1]),100)
    ax2.grid(True)
    if Facility=='1126':
        ax2.plot(line,line,linestyle='--',color='black')
    ax2.scatter(Ytestd[Facility][:,1],Ypredd[Facility][:,1],marker=plotstuff[Facility][-1],label=plotstuff[Facility][0])#,c=Xtest[:,-2])
    # ax2.legend(prop={'size':8})
    if norm:
        ax2.set_xlabel('Truth') 
        ax2.set_ylabel('Prediction') 
        ax2.text(0.05,0.92-offset,f"Max = {normd[Facility][1]:.3f}%",verticalalignment='bottom',transform=ax2.transAxes,bbox=props, color=plotstuff[Facility][-2],fontsize=13)

    else:
        ax2.set_xlabel('Truth [%]')
        ax2.set_ylabel('Prediction [%]')
    ax2.set_title('Full Energy Spread')#,fontsize=title_size)

    
    line=np.linspace(np.amin(Ytestd[Facility][:,2]),np.amax(Ytestd[Facility][:,2]),100)
    ax3.grid(True)
    if Facility=='1126':
        ax3.plot(line,line,linestyle='--',color='black')
    ax3.scatter(Ytestd[Facility][:,2],Ypredd[Facility][:,2],marker=plotstuff[Facility][-1],label=plotstuff[Facility][0])#,c=Xtest[:,-2])
    # ax3.legend(prop={'size':8})
    if norm:
        ax3.set_xlabel('Truth') 
        ax3.set_ylabel('Prediction') 
        ax3.text(0.05,0.92-offset,f"Max = {normd[Facility][2]*1000:.2f} fs",verticalalignment='bottom',transform=ax3.transAxes,bbox=props, color=plotstuff[Facility][-2],fontsize=13)

    else:
        ax3.set_ylabel('Prediction [ps]')
        ax3.set_xlabel('Truth [ps]')
    ax3.set_title('Bunch Length')#,fontsize=title_size)
    
    
    line=np.linspace(np.amin(Ytestd[Facility][:,3]),np.amax(Ytestd[Facility][:,3]),100)
    ax4.grid(True)
    if Facility=='1126':
        ax4.plot(line,line,linestyle='--',color='black')
    ax4.scatter(Ytestd[Facility][:,3],Ypredd[Facility][:,3],marker=plotstuff[Facility][-1],label=plotstuff[Facility][0])#,c=Xtest[:,-2])
    # ax4.legend(prop={'size':8})
    if norm:
        ax4.set_xlabel('Truth') 
        ax4.set_ylabel('Prediction') 
        if Facility == '1126':
            ax4.text(0.05,0.92-offset,f"Max = {normd[Facility][3]:.2f} /ps",verticalalignment='bottom',transform=ax4.transAxes,bbox=props, color=plotstuff[Facility][-2],fontsize=13)
        else:
            ax4.text(0.05,0.92-offset*1.2,f"Max = {normd[Facility][3]:.2f} /ps$^2$",verticalalignment='bottom',transform=ax4.transAxes,bbox=props, color=plotstuff[Facility][-2],fontsize=13)

    else:
        ax4.set_xlabel('Truth [/ps$^2$]')
        ax4.set_ylabel('Prediction [/ps$^2$]')
    ax4.set_title('Chirp')#,fontsize=title_size)
    offset+=0.075
    # ax4.grid(True)
    # ax4.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    # ax4.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    # ax5.ticklabel_format(style='sci', scilimits=(0,0))
    # ax6.ticklabel_format(style='sci', scilimits=(0,0))
    
plt.subplots_adjust( wspace=0.25, hspace=0.22 )
plt.savefig('figs/MFVD_BPCorrPlots_AllNorm_wMax_new1126.png',dpi=dpi,bbox_inches='tight')
#%%
# plt.rcParams['font.family'] = 'Arial'
# plt.rcParams['font.size'] = 13

fig,((ax1,ax2),(ax3,ax4))=plt.subplots(2,2,figsize=(11, 11),dpi=dpi)#,width_ratios=[5,5,5,5])

props=dict(boxstyle='round', facecolor='none', alpha=0.5)

offset=0.
norm=True

keys=['1126', 'Fermi','SwissFEL_XBand', 'SwissFEL_CBand']
zord={keys[0]:0,keys[1]:3,keys[2]:1,keys[3]:2}

for Facility in keys:
        
    diffsE=Ytestd[Facility][:,0]-Ypredd[Facility][:,0]
    diffE=Ytestd[Facility][:,1]-Ypredd[Facility][:,1]
    diffB=Ytestd[Facility][:,2]-Ypredd[Facility][:,2]
    diffC=Ytestd[Facility][:,3]-Ypredd[Facility][:,3]
    
    diffsEcalc=YtestdH[Facility][:,0]-YpreddH[Facility][:,0]
    diffEcalc=YtestdH[Facility][:,1]-YpreddH[Facility][:,1]
    diffBcalc=YtestdH[Facility][:,2]-YpreddH[Facility][:,2]
    diffCcalc=YtestdH[Facility][:,3]-YpreddH[Facility][:,3]
    
    RMSX=(np.sum(diffsEcalc**2)/len(diffsEcalc))**(1/2)
    RMSY=(np.sum(diffEcalc**2)/len(diffEcalc))**(1/2)
    RMSB=(np.sum(diffBcalc**2)/len(diffBcalc))**(1/2)
    RMSC=(np.sum(diffCcalc**2)/len(diffCcalc))**(1/2)
    
    RX = 1-np.sum(diffsE**2)/np.sum((Ytestd[Facility][:,0]-np.mean(Ytestd[Facility][:,0]))**2)
    RY = 1-np.sum(diffE**2)/np.sum((Ytestd[Facility][:,1]-np.mean(Ytestd[Facility][:,1]))**2)
    RB = 1-np.sum(diffB**2)/np.sum((Ytestd[Facility][:,2]-np.mean(Ytestd[Facility][:,2]))**2)
    RC = 1-np.sum(diffC**2)/np.sum((Ytestd[Facility][:,3]-np.mean(Ytestd[Facility][:,3]))**2)
    
    ax1.hist(diffsE,bins=50,label=plotstuff[Facility][0])
    if norm:
        ax1.set_xlabel(r'Slice Energy Spread Error')
        ax1.text(0.05,0.95-offset,f"$\sigma$ = {RMSX*1e3:.1f}e-3%",verticalalignment='top',transform=ax1.transAxes,bbox=props, color=plotstuff[Facility][-2],fontsize=13)
#\n$R^2$ = {RX*100:.1f}%
    else:
        ax1.set_xlabel(r'Slice Energy Spread Error [%]')
        ax1.text(0.05,0.95-offset,f"$\sigma$= {RMSX:.5f}%",verticalalignment='top',transform=ax1.transAxes,bbox=props, color=plotstuff[Facility][-2],fontsize=12)
    ax1.set_ylabel('Counts')
    ax1.legend(loc='upper right', fontsize=11)
    
    ax2.hist(diffE,bins=50)
    if norm:
        ax2.set_xlabel(r'Full Energy Spread Error')
        ax2.text(0.05,0.95-offset,f"$\sigma$ = {RMSY*1e3:.1f}e-3%",verticalalignment='top',transform=ax2.transAxes,bbox=props,color=plotstuff[Facility][-2], fontsize=13)
#\n$R^2$ = {RY*100:.1f}%
    else:
        ax2.set_xlabel(r'Full Energy Spread Error [%]')
        ax2.text(0.05,0.95-offset,f"$\sigma$= {RMSY:.5f}%",verticalalignment='top',transform=ax2.transAxes,bbox=props,color=plotstuff[Facility][-2])

    ax3.hist(diffB,bins=50,zorder=zord[Facility])
    if norm:
        ax3.set_xlabel(r'Bunch Length Error')
        ax3.text(0.05,0.95-offset,f"$\sigma$ = {RMSB*1000:.1f} fs",verticalalignment='top',transform=ax3.transAxes,bbox=props,color=plotstuff[Facility][-2], fontsize=13)
#\n$R^2$ = {RB*100:.1f}%
    else:
        ax3.set_xlabel(r'Bunch Length Error [ps]') 
        ax3.text(0.05,0.95-offset,f"$\sigma$= {RMSB*1000:.5f} fs",verticalalignment='top',transform=ax3.transAxes,bbox=props,color=plotstuff[Facility][-2])
    ax3.set_ylabel('Counts')
    
    ax4.hist(diffC,bins=50)
    if norm:
        ax4.set_xlabel(r'Chirp Error')
        if Facility == '1126':
            ax4.text(0.050,0.95-(offset*1),f"$\sigma$ = {RMSC:.1f} /ps",verticalalignment='top',transform=ax4.transAxes,bbox=props,color=plotstuff[Facility][-2], fontsize=13)
        else:
            ax4.text(0.050,0.95-(offset*1.1),f"$\sigma$ = {RMSC:.1f} /ps$^2$",verticalalignment='top',transform=ax4.transAxes,bbox=props,color=plotstuff[Facility][-2], fontsize=13)
#\n$R^2$ = {RC*100:.1f}%\n$R^2$ = {RC*100:.1f}%
    else:
        ax4.set_xlabel('Chirp Error [/ps$^2$]')
        ax4.text(0.050,0.95-(offset*1.1),f"$\sigma$= {RMSC:.4f} /ps$^2$",verticalalignment='top',transform=ax4.transAxes,bbox=props,color=plotstuff[Facility][-2])
        
    
    offset+=0.085
plt.subplots_adjust(wspace=0.12,hspace=0.17)
plt.savefig('figs/MFVD_BPHists_AllNorm_new1126.png',dpi=400,bbox_inches='tight')
