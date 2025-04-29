# -*- coding: utf-8 -*-
"""
Created on Mon Oct 30 11:11:34 2023

@author: johlun
"""

import sympy

k2,k3,k4,k5,l,d1,d2,d3,d4,d=sympy.symbols('k2 k3 k4 k5 l d1 d2 d3 d4 d')

k3,k4,k5,l,d1,d2,d3,d4=1.016902,0,-0.801358,0.2,5.54,4.28,5.57,20.01 #QHXs[1]-QH(X-1)s[1] for dist., strengths from 23-11-07 elog

quad_si_start = 332.754  # SP01M QH2
quad_si_end = 332.954  # SP01M QH2
screen_si = 368.2547  # SP01S CAM 09

QH2s=[332.754,332.954]

QH3s=[338.294,
338.494]

QH4s=[342.574,
342.774]

QH5s=[348.144,
348.344]

l = quad_si_end - quad_si_start
d = screen_si - quad_si_end + \
    l / 2


sig11,sig12,sig22=sympy.symbols('sig11 sig12 sig22')

Msig=sympy.Matrix([[sig11,sig12],[sig12,sig22]])

Mq2=sympy.Matrix([[1,0],[k2*l,1]])
Mq3=sympy.Matrix([[1,0],[k3*l,1]])
Mq4=sympy.Matrix([[1,0],[k4*l,1]])
Mq5=sympy.Matrix([[1,0],[k5*l,1]])



Md1=sympy.Matrix([[1,d1],[0,1]])
Md2=sympy.Matrix([[1,d2],[0,1]])
Md3=sympy.Matrix([[1,d3],[0,1]])
Md4=sympy.Matrix([[1,d4],[0,1]])

total=Md4@Mq5@Md3@Mq4@Md2@Mq3@Md1@Mq2
totalold=sympy.Matrix([[1+k2*d*l,d],[k2*l,1]])

Msigdet=total@Msig@total.T
Msigdetold=totalold@Msig@totalold.T

print('new='+str(sympy.expand(Msigdet[0])))
print('old='+str(sympy.expand(Msigdetold[0])))
