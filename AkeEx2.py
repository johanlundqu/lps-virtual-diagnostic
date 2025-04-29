# -*- coding: utf-8 -*-
"""
Created on Mon May 27 11:16:55 2024

@author: johlun
"""

import numpy as np
import matplotlib.pyplot as plt

e=1.602176634e-19
c=299792458.
m=9.1093837015e-31
A=207
E0=A*938.3 #938.3 MeV
# E0=938.3
def p(rB):
    return 0.2995*rB*1e3
# def E(rB):
#     return np.sqrt(c**2*e*rB**2+0.511e6**2)
def E(p):
    return np.sqrt(p**2+E0**2)

def rhoB(Ek):
    return np.sqrt((Ek+E0)**2-E0**2)/(299.5)

rB=np.linspace(0,0.03,100)

pl=p(rB)
El=E(pl)
Ekl=(El-E0)
gaml=El/(E0)
betal=np.sqrt(1-gaml**-2)

fig,[[ax1,ax2],[ax3,ax4]]=plt.subplots(2,2)
fig.tight_layout()
ax1.plot(rB,betal)
ax1.set_ylabel(r'$\beta$ [m]')
ax1.set_xlabel(r'$\rho$B [Tm]')
ax2.plot(rB,Ekl)
ax2.set_ylabel(r'$E_k$ [MeV]')
ax2.set_xlabel(r'$\rho$B [Tm]')
ax3.plot(rB,pl)
ax3.set_ylabel(r'p [MeV/c]')
ax3.set_xlabel(r'$\rho$B [Tm]')
ax4.plot(rB,gaml)
ax4.set_ylabel(r'$\gamma$')

ax4.set_xlabel(r'$\rho$B [Tm]')
plt.show()

# plt.savefig('figs/AkePb.png',dpi=200)
# plt.plot(rB,Ekl)
#%% EX 3
def By(x):
    return 1/300+0.45*x+23/2*x**2
def SXpol(x,y):
    return 3*x**2*y-y**3#+0.01**3
def multpol(x,y):
    return -1*x*y-100.0/6*(3*x**2*y-y**3)#1/300*y+0.45*x*y+23.0/6*(3*x**2*y-y**3) #beta*E/(e*c)23
i=0
j=0

multxy=np.zeros((1000,1000))
SXxy=np.zeros((1000,1000))
xy=np.zeros((1000,1000,2))
xl=np.linspace(-0.05,0.05,1000)
for x in xl:
    for y in xl:
        SXxy[i,j]=SXpol(x,y)
        multxy[i,j]=multpol(x,y)
        
        xy[i,j,0]=x
        xy[i,j,1]=y
        
        i+=1
    i=0
    j+=1

x=np.linspace(0,0.01,1000)

dx = (xl[1]-xl[0])/2.
dy = dx
extent = np.array([xl[0]-dx, xl[-1]+dx, xl[0]-dy, xl[-1]+dy])*100

# plt.figure()
# plt.plot(x,By(x))

xypol=xy[np.where((multxy > 4e-5) & (multxy < 4.9e-5))]*100 #8.6
xypol_neg=xy[np.where((multxy < -4e-5) & (multxy > -4.9e-5))]*100
plt.figure()
plt.imshow(multxy,origin="lower",extent=extent)
plt.scatter(xypol[:,0],xypol[:,1],marker='+',color='b')
plt.scatter(xypol_neg[:,0],xypol_neg[:,1],marker='+',color='b')
plt.scatter(0.,0.,marker='+',color='r')
# plt.colorbar()
plt.xlabel('x [cm]')
plt.ylabel('y [cm]')
# plt.savefig('figs/AkeEX3.png',dpi=300,bbox_inches='tight')
#%% EX4
m=-100
s=m*(3e9/c)
R=12.5e-3
mu0=4*np.pi*1e-7

Itot=s*R**3/(6*mu0)
ItotQ=-1/(3e9/c)*R**2/(2*mu0)
print(Itot,ItotQ)