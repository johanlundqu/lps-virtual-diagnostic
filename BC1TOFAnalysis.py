# -*- coding: utf-8 -*-
"""
Created on Thu Oct 19 15:36:40 2023

@author: johlun
"""

import matplotlib.pyplot as plt
import numpy as np

#2023-10-19
filltime=np.linspace(2.45,3.1,14)
energy=np.linspace(-0.0142,0.0182,14)
SXamps=[8,8,0,9.5,2]

# tof=np.array([993.6,994.3,994.9,995.5,996.2,997.1,997.6,998.0,998.7,999.3,999.1,999.4,999.3,1000]) #SXAmp 8 A
# tof2=np.array([992.4,993.4,994.4,995.1,995.7,996.1,996.8,997.2,997.7,998.2,998.5,998.7,999.2,999.8]) #SX Amp 8 A V2
# tof3=np.array([991.9,992.4,993.1,993.8,994,994.7,995.6,996.2,997.1,997.8,998.6,999.3]) #SX Amp 0 A
# tof4=np.array([991.9,992.9,993.9,994.0,994.6,995.3,996.0,996.3,996.8,997.0,997.6,998.1,999.2,999.3]) #SX Amp 9.5 A
# tof5=np.array([992.2,992.9,993.3,993.6,995.2,995.6,996.5,996.8,997.5,997.9,998.8,999.2]) #SX Amp 2.0 A
############

#2023-11-08
SXamps=[7.5,7.5]

tof=np.array([1111.4, 1112.6,1113.7,1114.9,1115.9,1117]) #sx amp 7.5
BPM01=np.array([5.09677e6,3.16134e6,387330,-2.18486e6,-4.262903e6,-5.7238e6]) #nm
BPM03=np.array([459677,259795,179887,169582,176867,193630]) #WRONG BPM, should be BPM02

tof2=np.array([1111.2,1112.4,1113.7,1115,1116.3,1117.5]) #Feedback ON
BPM01v2=np.array([5.15096e6,3.22373e6,398738,-2.1992e6,-4.28009e6,-5.73474e6]) #nm
BPM03v2=np.array([459677,259795,179887,169582,176867]) #WRONG BPM, should be 02

tof3=np.array([1110.8,1111.2,1111.7,1112.2,1112.7,1113.4]) #New snap
BPM01v3=np.array([5.3662e6,4.26367e6,1.57335e6,-1.09644e6,-3.39487e6,-5.08975e6]) #nm
BPM03v3=np.array([-5.10176e6,-4.05326e6,-1.55441e6,865652,2.98016e6,4.6011e6]) 

tof4=np.array([1110.8,1110.8,1111.3,1111.5,1111.8,1111.9,1112.2,1112.8,1113,1113.3,1113.7]) #Same snap, more points
BPM01v4=np.array([5.52607e6,4.22377e6,2.94715e6,1.5917e6,237495,-1.06209e6,-2.28986e6,-3.36231e6,-4.29671e6,-5.06803e6,-5.67956e6]) #nm
BPM03v4=np.array([-5.10588e6,-4.01126e6,-2.80876e6,-1.56769e6,-339493,837091,1.95967e6,2.96674e6,3.83741e6,4.58122e6,5.18328e6]) 

tof5=np.array([1108.6, #New widget
1109.0,
1109.3,
1109.8,
1110.0,
1110.5])
BPM01v5=np.array([5.3662e6,4.26367e6,1.57335e6,-1.09644e6,-3.39487e6,-5.08975e6]) #nm
BPM03v5=np.array([-5.10176e6,-4.05326e6,-1.55441e6,865652,2.98016e6,4.6011e6])

tof6=np.array([1115.6,
1116.6,
1118.4,
1120.1,
1121.6,
1123.2])
BPM01v6=np.array([5.05363e6,
3.88213e6,
1.178e6,
-1.49271e6,
-3.73348e6,
-5.33568e6])
BPM03v6=np.array([-4.8525e6,
-3.72924e6,
-1.23959e6,
1.18324e6,
3.25862e6,
4.80097e6])

###########

disp=352e6 #nm
tofall=[tof,tof2,tof3,tof4,tof5,tof6]
BPM01all=[BPM01,BPM01v2,BPM01v3,BPM01v4,BPM01v5,BPM01v6]
BPM03all=[BPM03,BPM03v2,BPM03v3,BPM03v4,BPM03v5,BPM03v6]

pathl=tof*1e-12*2.99e8
# energy=energy[:len(pathl)]
energy=BPM01/disp
fit=np.polyfit(energy[:],pathl,1)

# plt.figure()
# plt.scatter(filltime[:],tof,marker='+')
# plt.plot(energy[:-4], fit[0]*energy[:-4]**2+fit[1]*energy[:-4]+fit[2], color='r', label=f'{fit[0]:.5f}*ft^2+{fit[1]:.5f}*ft+{fit[0]:.5f}')
# plt.xlabel('Filltime [$\mu$s]')
# plt.ylabel('Time-of-flight [ps]')
# plt.grid()
# plt.legend()

plt.figure()
amp=0
for i in [-1]:
    pathl=tofall[i]*1e-12*2.99e8
    # energy=np.linspace(-0.0142,0.0182,14)
    # energy=energy[:len(pathl)]
    energy=BPM01all[i]/disp
    # energy=BPM03all[i]/-disp

    fit=np.polyfit(energy[:],pathl,2)
    plt.scatter(energy[:],pathl,marker='+')
    plt.plot(energy[:], fit[0]*energy[:]**2+fit[1]*energy[:]+fit[2],linestyle='--', label=f'BPM02, {fit[0]:.4f}*$\Delta$E/E^2+{fit[1]:.4f}*$\Delta$E/E+{fit[0]:.1f}')
    amp+=1
plt.xlabel('$\Delta$E/E')
plt.ylabel('Path Length [m]')
plt.grid()
plt.legend(fontsize='small')
# plt.title('BC1 SX Amp = 2 A')
# plt.savefig('figs/1109TOFCurveBPM02.png',dpi=400,bbox_inches='tight')
