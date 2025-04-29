# -*- coding: utf-8 -*-
"""
Created on Mon May  6 11:53:41 2024

@author: johlun
"""

import numpy as np

def fitTwissParameters(A, sigMean, sigErr):
    sigMeanSquared = sigMean ** 2
    sigErrSquared = sigErr ** 2
    
    B = np.zeros((len(A), 3))
    B[:, 0] = A[:, 0] / sigErrSquared
    B[:, 1] = A[:, 1] / sigErrSquared
    B[:, 2] = A[:, 2] / sigErrSquared
    
    C = np.linalg.inv(B.T.dot(B))
    
    b = sigMeanSquared / sigErrSquared
    a = np.dot(C, np.dot(B.T, b))
    
    emitt = np.sqrt(a[0] * a[2] - a[1] ** 2)
    beta = a[0] / emitt
    alpha = -a[1] / emitt
    gamma = a[2] / emitt
    
    NablaF = np.zeros((4, 3))
    NablaF[0, 0] = a[2] / (2 * emitt)
    NablaF[0, 1] = -a[1] / emitt
    NablaF[0, 2] = a[0] / (2 * emitt)
    
    NablaF[1, 0] = 1 / emitt - a[0] * NablaF[0, 0] / emitt ** 2
    NablaF[1, 1] = -a[0] * NablaF[0, 1] / emitt ** 2
    NablaF[1, 2] = -a[0] * NablaF[0, 2] / emitt ** 2
    
    NablaF[2, 0] = a[1] * NablaF[0, 0] / emitt ** 2
    NablaF[2, 1] = -1 / emitt + a[1] * NablaF[0, 1] / emitt ** 2
    NablaF[2, 2] = a[1] * NablaF[0, 2] / emitt ** 2
    
    NablaF[3, 0] = -a[2] * NablaF[0, 0] / emitt ** 2
    NablaF[3, 1] = -a[2] * NablaF[0, 1] / emitt ** 2
    NablaF[3, 2] = 1 / emitt - a[2] * NablaF[0, 2] / emitt ** 2
    
    sigmaFSquared = np.dot(NablaF, np.dot(C, NablaF.T))
    
    betaErr = np.sqrt(sigmaFSquared[1, 1])
    alphaErr = np.sqrt(sigmaFSquared[2, 2])
    gammaErr = np.sqrt(sigmaFSquared[3, 3])
    emittErr = np.sqrt(sigmaFSquared[0, 0])
    
    out = [emitt, beta, alpha, gamma]
    outErr = [emittErr, betaErr, alphaErr, gammaErr]
    
    return out, outErr

def matrix_A(mIn):
    if len(mIn.shape) == 2 and mIn.shape[0] == 4 and mIn.shape[1] == 4:
        tmp = mIn[:2, :2]
        mOutX = [tmp[0, 0] ** 2, 2 * tmp[0, 0] * tmp[0, 1], tmp[0, 1] ** 2]
        tmp = mIn[2:, 2:]
        mOutY = [tmp[0, 0] ** 2, 2 * tmp[0, 0] * tmp[0, 1], tmp[0, 1] ** 2]
    elif len(mIn.shape) == 3 and mIn.shape[1] == 4 and mIn.shape[2] == 4:
        mOutX = np.zeros((mIn.shape[0], 3))
        mOutY = np.zeros((mIn.shape[0], 3))
        for i in range(mIn.shape[0]):
            tmp = mIn[i, :2, :2]
            mOutX[i, :] = [tmp[0, 0] ** 2, 2 * tmp[0, 0] * tmp[0, 1], tmp[0, 1] ** 2]
            tmp = mIn[i, 2:, 2:]
            mOutY[i, :] = [tmp[0, 0] ** 2, 2 * tmp[0, 0] * tmp[0, 1], tmp[0, 1] ** 2]
    else:
        print('wrong format')
    
    return mOutX, mOutY
