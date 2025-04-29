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
        for fac in keys:
            
            Ypred=f[fac]['Ypred'][:]
            Ytest=f[fac]['Ytest'][:]
            norms=f[fac]['norm'][:]
            
            Ypred[:,0]=Ypred[:,0]/norms[0]
            Ypred[:,1]=Ypred[:,1]/norms[1]
            Ypred[:,2]=Ypred[:,2]/norms[2]
            Ypred[:,3]=Ypred[:,3]/norms[3]
            
            Ytest[:,0]=Ytest[:,0]/norms[0]
            Ytest[:,1]=Ytest[:,1]/norms[1]
            Ytest[:,2]=Ytest[:,2]/norms[2]
            Ytest[:,3]=Ytest[:,3]/norms[3]
            
            Ypredd[fac]=Ypred
            Ytestd[fac]=Ytest
            
            YpreddH={i:f[i]['Ypred'][:] for i in keys}
            YtestdH={i:f[i]['Ytest'][:] for i in keys}
    else:
        Ypredd={i:f[i]['Ypred'][:] for i in keys}
        Ytestd={i:f[i]['Ytest'][:] for i in keys}
    
    
    
    

#%%

fig,((ax1,ax2),(ax3,ax4))=plt.subplots(2,2,figsize=(10, 10))
# ax5=ax4.secondary_xaxis(-0.2, transform=ax4.transData)
# ax6=ax4.secondary_yaxis(-0.2, transform=ax4.transData)
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 13

plotstuff={
    '1126':['MAX IV', '#1f77b4', '+'], #, , , 
    'Fermi':['FERMI', '#ff7f0e', '*'],
    'SwissFEL_XBand':['SwissFEL - Athos', '#2ca02c', '.'],
    'SwissFEL_CBand':['SwissFEL - Aramis', '#d62728', '^']}



Facility='SwissFEL_XBand'

for Facility in keys:
    
    line=np.linspace(np.amin(Ytestd[Facility][:,0]),np.amax(Ytestd[Facility][:,0]),100)
    if Facility=='1126':
        ax1.plot(line,line,linestyle='--',color='black')
    x1=ax1.scatter(Ytestd[Facility][:,0],Ypredd[Facility][:,0],marker=plotstuff[Facility][-1],label=plotstuff[Facility][0])# ,c=Xtest[:,-2])
    ax1.legend(prop={'size':8})
    if norm:
        ax1.set_xlabel('Truth') 
        ax1.set_ylabel('Prediction') 
    else:
        ax1.set_xlabel('Truth [%]') 
        ax1.set_ylabel('Prediction [%]') 
    ax1.set_title('Slice Energy Spread')
    
    line=np.linspace(np.amin(Ytestd[Facility][:,1]),np.amax(Ytestd[Facility][:,1])+0.1,100)
    if Facility=='1126':
        ax2.plot(line,line,linestyle='--',color='black')
    ax2.scatter(Ytestd[Facility][:,1],Ypredd[Facility][:,1],marker=plotstuff[Facility][-1],label=plotstuff[Facility][0])#,c=Xtest[:,-2])
    # ax2.legend(prop={'size':8})
    if norm:
        ax2.set_xlabel('Truth') 
        ax2.set_ylabel('Prediction') 
    else:
        ax2.set_xlabel('Truth [%]')
        ax2.set_ylabel('Prediction [%]')
    ax2.set_title('Full Energy Spread')

    
    line=np.linspace(np.amin(Ytestd[Facility][:,2]),np.amax(Ytestd[Facility][:,2]),100)
    if Facility=='1126':
        ax3.plot(line,line,linestyle='--',color='black')
    ax3.scatter(Ytestd[Facility][:,2],Ypredd[Facility][:,2],marker=plotstuff[Facility][-1],label=plotstuff[Facility][0])#,c=Xtest[:,-2])
    # ax3.legend(prop={'size':8})
    if norm:
        ax3.set_xlabel('Truth') 
        ax3.set_ylabel('Prediction') 
    else:
        ax3.set_ylabel('Prediction [ps]')
        ax3.set_xlabel('Truth [ps]')
    ax3.set_title('Bunch Length')
    
    
    line=np.linspace(np.amin(Ytestd[Facility][:,3]),np.amax(Ytestd[Facility][:,3]),100)
    if Facility=='1126':
        ax4.plot(line,line,linestyle='--',color='black')
    ax4.scatter(Ytestd[Facility][:,3],Ypredd[Facility][:,3],marker=plotstuff[Facility][-1],label=plotstuff[Facility][0])#,c=Xtest[:,-2])
    # ax4.legend(prop={'size':8})
    if norm:
        ax4.set_xlabel('Truth') 
        ax4.set_ylabel('Prediction') 
    else:
        ax4.set_xlabel('Truth [/ps$^2$]')
        ax4.set_ylabel('Prediction [/ps$^2$]')
    ax4.set_title('Chirp')
    # ax4.grid(True)
    # ax4.ticklabel_format(style='sci', axis='x', scilimits=(0,0))
    # ax4.ticklabel_format(style='sci', axis='y', scilimits=(0,0))
    # ax5.ticklabel_format(style='sci', scilimits=(0,0))
    # ax6.ticklabel_format(style='sci', scilimits=(0,0))

plt.subplots_adjust( wspace=0.25, hspace=0.27 )
plt.savefig('figs/MFVD_BPCorrPlots_AllNorm.png',dpi=400,bbox_inches='tight')
#%%
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 13

fig,((ax1,ax2),(ax3,ax4))=plt.subplots(2,2,figsize=(10, 10))#,width_ratios=[5,5,5,5])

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
    
    RMSX=np.sum(diffsEcalc**2)**(1/2)/len(diffsEcalc)
    RMSY=np.sum(diffEcalc**2)**(1/2)/len(diffEcalc)
    RMSB=np.sum(diffBcalc**2)**(1/2)/len(diffBcalc)
    RMSC=np.sum(diffCcalc**2)**(1/2)/len(diffCcalc)
    
    ax1.hist(diffsE,bins=50,label=plotstuff[Facility][0])
    if norm:
        ax1.set_xlabel(r'Slice Energy Spread Error')
        ax1.text(0.05,0.95-offset,f"$\sigma$= {RMSX:.5f}%",verticalalignment='top',transform=ax1.transAxes,bbox=props, color=plotstuff[Facility][-2],fontsize=10)

    else:
        ax1.set_xlabel(r'Slice Energy Spread Error [%]')
        ax1.text(0.05,0.95-offset,f"$\sigma$= {RMSX:.5f}%",verticalalignment='top',transform=ax1.transAxes,bbox=props, color=plotstuff[Facility][-2])
    ax1.set_ylabel('Counts')
    ax1.legend(loc='upper right', fontsize=10)
    
    ax2.hist(diffE,bins=50)
    if norm:
        ax2.set_xlabel(r'Full Energy Spread Error')
        ax2.text(0.05,0.95-offset,f"$\sigma$= {RMSY:.5f}%",verticalalignment='top',transform=ax2.transAxes,bbox=props,color=plotstuff[Facility][-2], fontsize=10)

    else:
        ax2.set_xlabel(r'Full Energy Spread Error [%]')
        ax2.text(0.05,0.95-offset,f"$\sigma$= {RMSY:.5f}%",verticalalignment='top',transform=ax2.transAxes,bbox=props,color=plotstuff[Facility][-2])

    ax3.hist(diffB,bins=50,zorder=zord[Facility])
    if norm:
        ax3.set_xlabel(r'Bunch Length Error')
        ax3.text(0.05,0.95-offset,f"$\sigma$= {RMSB*1000:.5f} fs",verticalalignment='top',transform=ax3.transAxes,bbox=props,color=plotstuff[Facility][-2], fontsize=10)

    else:
        ax3.set_xlabel(r'Bunch Length Error [ps]') 
        ax3.text(0.05,0.95-offset,f"$\sigma$= {RMSB*1000:.5f} fs",verticalalignment='top',transform=ax3.transAxes,bbox=props,color=plotstuff[Facility][-2])
    ax3.set_ylabel('Counts')
    
    ax4.hist(diffC,bins=50)
    if norm:
        ax4.set_xlabel(r'Chirp Error')
        if Facility == '1126':
            ax4.text(0.050,0.95-(offset*1.1),f"$\sigma$= {RMSC:.4f} /ps",verticalalignment='top',transform=ax4.transAxes,bbox=props,color=plotstuff[Facility][-2], fontsize=10)
        else:
            ax4.text(0.050,0.95-(offset*1.1),f"$\sigma$= {RMSC:.4f} /ps$^2$",verticalalignment='top',transform=ax4.transAxes,bbox=props,color=plotstuff[Facility][-2], fontsize=10)

    else:
        ax4.set_xlabel('Chirp Error [/ps$^2$]')
        ax4.text(0.050,0.95-(offset*1.1),f"$\sigma$= {RMSC:.4f} /ps$^2$",verticalalignment='top',transform=ax4.transAxes,bbox=props,color=plotstuff[Facility][-2])
        
    
    offset+=0.075
plt.subplots_adjust(wspace=0.12)
plt.savefig('figs/MFVD_BPHists_AllNorm.png',dpi=400,bbox_inches='tight')
