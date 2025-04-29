import os
import pandas as pd
import glob
import h5py
import numpy as np
from PyTango import DeviceProxy as DP

from xopt.vocs import VOCS
from xopt.evaluator import Evaluator
from xopt.generators.bayesian import ExpectedImprovementGenerator
from xopt import Xopt

nameList=['SOLENOID_PS']
devList=[DP(i) for i in nameList]

vocs=VOCS(variables={i:[-1e6,1e6] for i in nameList}, 
          objectives={'f':'MINIMIZE'})


def main(input_dict):
        return {'f':0.}

# Loads the latest data file and adds to current run
def load_from_file(X):
    ListOfFiles = glob.glob(os.getcwd() + '/emitt_data/*')
    file = max(ListOfFiles, key = os.path.getctime)
    with h5py.File(file) as f:
        dataf=f['EMITTANCE_KEY']
    datax=np.array([i.Current for i in devList])
    data=pd.DataFrame([dataf,datax],index_col=0,columns=nameList)
    Xopt.add_data(X, data)
    # list_of_files = glob.glob(os.getcwd() + '/xopt_data_*.csv')
    # latest_file = max(list_of_files, key = os.path.getctime)
    # data = pd.read_csv(latest_file, index_col=0)
    # Xopt.add_data(X, data)

evaluator = Evaluator(function=main)
generator = ExpectedImprovementGenerator(vocs=vocs)
X = Xopt(evaluator=evaluator,generator=generator,vocs=vocs)
#%%

load_from_file(X)
print("OPTIMUM SETTINGS:"+str(X.print_optmium))
