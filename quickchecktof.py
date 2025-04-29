# -*- coding: utf-8 -*-
"""
Created on Fri May 31 15:10:06 2024

@author: johlun
"""

import numpy as np
import matplotlib.pyplot as plt

ft=np.linspace(-0.05,0.05,100)
def poly(x):
    return -0.3*x**3+0.1*x**2+0.0323*x
def poly2(x):
    return 0.1*x**2+0.0323*x
def poly3(x):
    return 0.0323*x
plt.plot(ft,poly(ft))
plt.plot(ft,poly2(ft))
plt.plot(ft,poly3(ft))
