import nibabel as nib, numpy as np, matplotlib, pandas as pd
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
d=pd.read_csv('labelAllen_v1/skull/RL_All_label_remap.csv'); reg=dict(zip(d.label,d.tissueRegion_Name)); nm=dict(zip(d.label,d.Name))
lut=np.full(400,8)
for k,r in reg.items():
    c={'background':0,'Head':1,'Skull':2,'WM':3,'GM':4,'Cereb':5,'Cereb_nu':5}.get(r,8)
    if r=='CSF': c=9 if ('ventricle' in nm[k]) else (6 if 'Dura' in nm[k] else 7)
    lut[k]=c
cmap=ListedColormap(["#1f3b70","#2ca02c","#f5f5dc","#ff7f0e","#17becf","#d62728","#e377c2","#aec7e8","#8c8c8c","#4b6cd6"])
rows=[('step1_wm_r025_skul06_grid0.5mm/surface_pull_wm_band3.nii.gz','pull bande 3, sans GM fixe'),
      ('step1_wm_fixgm_r025_skul06/surface_pull_wm_band1.5_fixGM1mm.nii.gz','pull bande 1.5, LCR + GM 1 mm fixes'),
      ('step1_wm_fixgm_r025_skul06/surface_pull_wm_band2_fixGM1mm.nii.gz','pull bande 2, LCR + GM 1 mm fixes'),
      ('step1_wm_r025_skul06_grid0.5mm/surface_push_wm_band3.nii.gz','push bande 3, sans GM fixe'),
      ('step1_wm_fixgm_r025_skul06/surface_push_wm_band2_fixGM1mm.nii.gz','push bande 2, LCR + GM 1 mm fixes')]
fig,ax=plt.subplots(len(rows),4,figsize=(16,4*len(rows)))
for r,(f,t) in enumerate(rows):
    v=nib.load('test_data_synth/spatial/'+f).dataobj
    y=100
    for c in range(4):
        sl=np.asarray(v[600:840,y,560:800,c]) if c<v.shape[3] else None
        ax[r,c].imshow(np.rot90(lut[sl]),cmap=cmap,vmin=0,vmax=9,interpolation='nearest'); ax[r,c].set_xticks([]); ax[r,c].set_yticks([])
        ax[r,c].set_title(f"{t}\n{'original' if c==0 else 'A = '+str([0.5,1,1.5][c-1] if 'fixGM' in f else [0.5,1,2][c-1])+' mm'}",fontsize=9)
plt.tight_layout(); plt.savefig('test_data_synth/spatial/step1_wm_fixgm_r025_skul06/zoom_cortex_0.25mm.png',dpi=90)
