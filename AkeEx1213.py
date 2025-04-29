# -*- coding: utf-8 -*-
"""
Created on Tue Oct 15 16:48:46 2024

@author: johlun
"""
import numpy as np
import matplotlib.pyplot as plt

V=1.2e6
nu=3e-4
h=176
c=3e8
p0=3e9

def delta(U_0):
    return 2*U_0/(np.pi*h*nu*p0)*(np.sqrt(V**2/U_0**2-1)-np.arccos(U_0/V))

U_036=np.sqrt(delta(360e3))
print(U_036)

U_0l=np.linspace(0.1, 1.1999e6,1000)

deltal=np.sqrt(delta(U_0l))

plt.plot(U_0l,deltal)
plt.scatter(360e3,U_036,marker='*',color='r',label='$\delta$ = {}%, $U_0$=360.0 keV'.format(round(U_036*100,2)))
plt.ylabel('$\delta_{acc}$')
plt.xlabel('$U_0$ [eV]')
plt.scatter(8.613e5,np.sqrt(delta(8.613e5)),marker='*',color='g',label='$\delta$ = {}%, $U_0$=861.3 keV'.format(round(np.sqrt(delta(8.613e5))*100,3)))
plt.grid()
plt.legend()
# plt.savefig('figs/AkeEx12.png',dpi=250,bbox_inches='tight')

