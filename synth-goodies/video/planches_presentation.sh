#!/bin/bash
# Planches de presentation des labels m4 par groupe : une ligne (etat final valide) x 6 angles,
# etiquettes sur les colonnes 1, 4 et 6. Lancer depuis ~/synthgen
S=${1:-Svas_03}; M=${2:-test_data_synth/video/meshes_${S}_r05}
OUT=video/planches/presentation_$S
export DISPLAY=${DISPLAY_BLENDER:-:1}
LIST="Skull GM WM Cereb CSF hippo_amyg Thal striatum stn_ru_sn"
declare -A TITLE=([Skull]="Crane" [GM]="GM (lobes puis regions)" [WM]="WM" [Cereb]="Cervelet"
  [CSF]="Ventricules" [hippo_amyg]="Hippocampe / amygdale" [Thal]="Thalamus"
  [striatum]="Striatum / noyaux gris" [stn_ru_sn]="STN / RU / SN")
for T in $LIST; do
  blender -b --factory-startup -P video/video_explode.py -- --meshes $M --tissue $T --final-only \
     --label-cols 0 3 5 --tile 960 540 --title "${TITLE[$T]}" --out $OUT/$T --planche 2>&1 | grep -E "PLANCHE|Error"
done
env -u PYTHONPATH .venv/bin/python - <<P
from PIL import Image
fs=[f'$OUT/{t}/planche_explode_{t}.png' for t in '$LIST'.split()]
ims=[Image.open(f) for f in fs]
m=Image.new('RGB',(ims[0].width,sum(i.height for i in ims))); y=0
for i in ims: m.paste(i,(0,y)); y+=i.height
m.save('$OUT/presentation_labels_m4_$S.png')
print('$OUT/presentation_labels_m4_$S.png', m.size)
P
