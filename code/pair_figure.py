"""Show the common time axis on the first eligible P4 forward shift."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from process import OUT
from rq1 import save

d=pd.read_csv(OUT/'P4_paired.csv.gz')
g=d[(d.direction=='forward')&d.CH15.notna()].groupby('trial').get_group(
    d.loc[(d.direction=='forward')&d.CH15.notna(),'trial'].min())
t=g.host_s-g.host_s.iloc[0]
fig,axes=plt.subplots(3,1,figsize=(7,5.5),sharex=True,layout='constrained')
for col,ax,unit in zip([g.CH15,np.linalg.norm(g[['4892_gyr_x','4892_gyr_y','4892_gyr_z']],axis=1),
                         g.force_right_N],axes,['CH15 envelope (mV)','DOT 4892 (deg/s)','Right force (N)']):
    ax.plot(t,col,color='#176b71')
    ax.set_ylabel(unit)
axes[-1].set_xlabel('Seconds from first paired sample')
fig.suptitle(f'P4   |   Forward shift, round {g.trial.iloc[0]}   |   Behavioral alignment')
save(fig,'P4_paired_example')
