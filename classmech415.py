# -*- coding: utf-8 -*-
"""
Created on Fri Nov 17 15:33:34 2023

@author: johlun
"""

import sympy as sp

p_theta,p_x,m,l,theta,a,x,L_0,g=sp.symbols('p_theta p_x m l theta a x L_0 g')


A=sp.Matrix([[m*(1+4*a**2*x**2),2*m*l*(sp.cos(theta)+a*x*sp.sin(theta))],
             [2*m*l*(sp.cos(theta)+2*a*x*sp.sin(theta)),m*l**2]])

Ainv=A**-1
p=sp.Matrix([p_x,p_theta])

H=0.5*p.T*Ainv*p

L_0=-m*g*(a*x**2-l*sp.cos(theta))

H=H[0]-L_0

print(H)
