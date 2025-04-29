# -*- coding: utf-8 -*-
"""
Created on Tue Feb 13 14:54:17 2024

@author: johlun
"""

import sympy
import numpy as np

def make_M(m):
    return np.array([[m[0,0]**2,-2*m[0,0]*m[0,1],m[0,1]**2],[-m[0,0]*m[1,0],m[0,0]*m[1,1]+m[1,0]*m[1,0],-m[0,1]*m[1,1]],[m[1,0]**2,-2*m[1,0]*m[1,1],m[1,1]**2]])


L,a,g,b=sympy.symbols('L alpha gamma beta')
L=10.7
q2CS=np.array([156,65,(1+65**2)/156])
ML=np.array([[1,L],[0,1]])
MQ=np.array([[1,0],[-1.2*0.2,1]])
M=make_M(ML@MQ)
# M=np.array([[1,-2*L,L**2],[0,1,-L],[0,0,1]])
M=np.linalg.inv(M)
q1CS=M@q2CS
print(q1CS)