from ocelot import *
from ocelot.adaptors.elegant_lattice_converter import *
import matplotlib.pyplot as plt

SC = ElegantLatticeConverter()
read_cell = SC.elegant2ocelot('elegant.lte')
lattice = MagneticLattice(read_cell)
write_lattice(lattice, remove_rep_drifts=False)
lat=lattice.sequence
#%%
beam = Beam()
beam.E = 0.25
beam.beta_x = 41.1209
beam.beta_y = 86.3314
beam.alpha_x = 1.9630
beam.alpha_y = 4.0972


lat = MagneticLattice(lat)

tw0 = Twiss(beam)

tws=twiss(lat, tw0, nPoints = None)
#lat.update_transfer_maps()
#tws=twiss(lat, tw0, nPoints = None)
#lat.update_transfer_maps()
plot_opt_func(lat, tws, top_plot = ["E"])
plt.show()