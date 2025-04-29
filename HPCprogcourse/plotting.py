import numpy as np
import matplotlib.pyplot as plt

tasks=np.array([2,4,5,8,10,16,20])
loop_times=np.array([0.073351,0.044842,0.041806,0.031860,0.030001,0.025813,0.027751])
av_it_time=loop_times/1000 #2,4,8,16
av_calc_time=np.array([0.000062,0.000034,0.000028,0.000019,0.000014,0.000007,0.000006])
av_halo_time=np.array([0.000004,0.000004,0.000004,0.000003,0.000003,0.000003,0.000003])
norm_res=np.array([62.859264,62.321586,62.577517,62.255375,62.193570,61.755604,61.476972])

fig,ax1=plt.subplots()
ax2=ax1.twinx()
l1=ax2.scatter(tasks,norm_res,marker='+',color='r', label='||r$^2$(x,y)||')
l2=ax1.plot(tasks,loop_times,marker='+',linestyle='--',label='Loop time')

fig.legend(bbox_to_anchor=[0.9,0.89])

ax1.grid()

ax1.set_xlabel('Number of Tasks')
ax1.set_ylabel('Full iteration loop time [s]')
ax2.set_ylabel('||r$^2$(x,y)||')

plt.xticks(tasks)

# plt.savefig('taskvstime.png',dpi=200,bbox_inches='tight')
plt.show()

fig,ax1=plt.subplots()
ax2=ax1.twinx()
l1=ax2.scatter(tasks,av_halo_time,marker='+',color='r', label='Halo Exchange time')
l2=ax1.plot(tasks,av_calc_time,marker='+',linestyle='--',label='Calculation time')

fig.legend(bbox_to_anchor=[0.9,0.89])

ax1.grid()

ax1.set_xlabel('Number of Tasks')
ax1.set_ylabel('Average calculation time [s]')
ax2.set_ylabel('Average halo exchange time [s]')

plt.xticks(tasks)

# plt.savefig('taskvscalchalotime.png',dpi=200,bbox_inches='tight')
plt.show()