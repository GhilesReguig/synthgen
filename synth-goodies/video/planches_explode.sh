#!/bin/bash
# Planches explosion (3 lignes x 6 angles par tissu) puis planche combinee. Lancer depuis ~/synthgen
S=${1:-Svas_03}; M=${2:-test_data_synth/video/meshes_${S}_r05}
export DISPLAY=${DISPLAY_BLENDER:-:1}
for T in Skull GM WM Cereb Thal deep_nuclei; do
  blender -b --factory-startup -P video/video_explode.py -- --meshes $M --tissue $T \
     --out video/planches/explode_${T}_$S --planche 2>&1 | grep -E "PLANCHE|Error"
done
blender -b --factory-startup -P video/video_explode.py -- --meshes $M --tissue CSF --csf-mode shell \
     --out video/planches/explode_CSF_$S --planche 2>&1 | grep -E "PLANCHE|Error"
env -u PYTHONPATH .venv/bin/python - <<P
from PIL import Image; import glob
fs=[f'video/planches/explode_{t}_$S/planche_explode_{t}.png' for t in 'Skull GM WM Cereb Thal deep_nuclei CSF'.split()]
ims=[Image.open(f) for f in fs]
m=Image.new('RGB',(ims[0].width,sum(i.height for i in ims))); y=0
for i in ims: m.paste(i,(0,y)); y+=i.height
m.save('video/planches/planche_explode_all_$S.png')
P
