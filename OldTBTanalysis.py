# -*- coding: utf-8 -*-
"""
Just looking into some stuff in bachelor data. (Mysterious dip in TbT data when kicking at specific amplitudes)
"""

import numpy as np
import matplotlib.pyplot as plt

maxt=np.load('r1 2019-2-20 22_23_5, PINGS_ pingx=4050, pingy=0 80~1.npz','r')
x=maxt['X']
maxx=np.array([np.amax(np.fft.fft(i[:200]*1e-6))**2 for i in x])
plt.plot(maxx*1e-5)
plt.title('2019 Beta X, 4 kV kick, WRONG ORDER')
plt.ylabel('FFT Amplitude [mm$^2$]')
plt.xlabel('BPM Nr.')