# -*- coding: utf-8 -*-
"""
Created on Wed Feb 26 09:21:08 2025

@author: johlun
"""

import numpy as np
import matplotlib.pyplot as plt

tasks=np.array([1,2,4,8,12])
loop_times=np.array([0.316176,0.208407,0.136679,0.129824,0.053089])
av_it_time=loop_times/1000 #2,4,8,16
av_calc_time=np.array([0.000144,0.000082,0.000048,0.000034,0.000006])
av_halo_time=np.array([0.000006,0.000006,0.000006,0.000008,0.000011])
norm_res=np.array([62.321586,62.321586,62.321586,62.321586,62.321586])

fig,ax1=plt.subplots()
ax2=ax1.twinx()
l1=ax2.scatter(tasks,norm_res,marker='+',color='r', label='||r$^2$(x,y)||')
l2=ax1.plot(tasks,loop_times,marker='+',linestyle='--',label='Loop time')

fig.legend(bbox_to_anchor=[0.9,0.89])

ax1.grid()

ax1.set_xlabel('Number of Threads')
ax1.set_ylabel('Full iteration loop time [s]')
ax2.set_ylabel('||r$^2$(x,y)||')

plt.xticks(tasks)

plt.savefig('taskvstimeOMP.png',dpi=200,bbox_inches='tight')
plt.show()

fig,ax1=plt.subplots()
ax2=ax1.twinx()
l1=ax2.scatter(tasks,av_halo_time,marker='+',color='r', label='Halo Exchange time')
l2=ax1.plot(tasks,av_calc_time,marker='+',linestyle='--',label='Calculation time')

fig.legend(bbox_to_anchor=[0.8,0.89])

ax1.grid()

ax1.set_xlabel('Number of Threads')
ax1.set_ylabel('Average calculation time [s]')
ax2.set_ylabel('Average halo exchange time [s]')

plt.xticks(tasks)

plt.savefig('taskvscalchalotimeOMP.png',dpi=200,bbox_inches='tight')
plt.show()

'''
Read xdim=640 ydim=800
Read cx=0.400000 cy=-0.400000
Read maxiter=1000
Time for update loop: 0.316176 s
 Average time per cycle: 0.000316 s
 Average time for calculation: 0.000144 s
 Average time for halo exchange: 0.000006 s
Norm of residum: 62.321586 after 1000 iterations
max 99.997321  min 0.000000
Time for full code: 1.015690 s
Read xdim=640 ydim=800
Read cx=0.400000 cy=-0.400000
Read maxiter=1000
Time for update loop: 0.208407 s
 Average time per cycle: 0.000208 s
 Average time for calculation: 0.000082 s
 Average time for halo exchange: 0.000006 s
Norm of residum: 62.321586 after 1000 iterations
max 99.997321  min 0.000000
Time for full code: 0.435214 s
Read xdim=640 ydim=800
Read cx=0.400000 cy=-0.400000
Read maxiter=1000
Time for update loop: 0.136679 s
 Average time per cycle: 0.000137 s
 Average time for calculation: 0.000048 s
 Average time for halo exchange: 0.000006 s
Norm of residum: 62.321586 after 1000 iterations
max 99.997321  min 0.000000
Time for full code: 0.554113 s
Read xdim=640 ydim=800
Read cx=0.400000 cy=-0.400000
Read maxiter=1000
Time for update loop: 0.129824 s
 Average time per cycle: 0.000130 s
 Average time for calculation: 0.000034 s
 Average time for halo exchange: 0.000008 s
Norm of residum: 62.321586 after 1000 iterations
max 99.997321  min 0.000000
Time for full code: 0.284231 s
Read xdim=640 ydim=800
Read cx=0.400000 cy=-0.400000
Read maxiter=1000
Time for update loop: 0.053089 s
 Average time per cycle: 0.000053 s
 Average time for calculation: 0.000006 s
 Average time for halo exchange: 0.000011 s
Norm of residum: 62.321586 after 1000 iterations
max 99.997321  min 0.000000
Time for full code: 0.621868 s
'''