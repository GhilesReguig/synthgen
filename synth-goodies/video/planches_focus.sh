#!/bin/bash
# Planches "focus" : contexte en place et transparent (sans etiquette) + structure ciblee
# ecartee (etiquettes par region, fleches masquees si la region est cachee), titre. Seulement les colonnes etiquetees (1, 4, 6). Lancer depuis ~/synthgen
S=${1:-Svas_03}; M=${2:-test_data_synth/video/meshes_${S}_r05}
OUT=video/planches/focus_$S
export DISPLAY=${DISPLAY_BLENDER:-:1}
COMMON="--meshes $M --planche --label-cols 0 3 5 --only-label-cols --tile 960 540"
run() { # nom tissu titre args...
  local n=$1 t=$2 ti=$3; shift 3
  blender -b --factory-startup -P video/video_explode.py -- $COMMON --tissue $t --title "$ti" \
     --name $n --out $OUT/$n "$@" 2>&1 | grep -E "PLANCHE|Error"
}
# noyaux
run sub_thal subcortical "Focus\nthalamus (x0.25)" --focus thal --focus-factor 0.25 --context-alpha 0.3
run sub_ha subcortical "Focus\nhippocampe / amygdale\n(x0.5)" --focus hippo amygdala --focus-factor 0.5 --context-alpha 0.35
run sub_stri subcortical "Focus\nstriatum + STN/RU/SN\n(x0.25)" --focus caudate putamen pallidum accumbens non_volbrain stn_ru_sn --focus-factor 0.25 --context-alpha 0.3
# GM par lobe
for L in frontal parietal temporal occipital limbic insula; do
  run gm_$L GM "Focus GM\n$L (x0.4)" --focus $L --focus-factor 0.4 --context-alpha 0.3
done
env -u PYTHONPATH .venv/bin/python - <<P
from PIL import Image
for out, lst in [('noyaux', 'sub_thal sub_ha sub_stri'), ('GM', 'gm_frontal gm_parietal gm_temporal gm_occipital gm_limbic gm_insula')]:
    ims=[Image.open(f'$OUT/{n}/planche_{n}.png') for n in lst.split()]
    m=Image.new('RGB',(ims[0].width,sum(i.height for i in ims))); y=0
    for i in ims: m.paste(i,(0,y)); y+=i.height
    m.save(f'$OUT/focus_{out}_$S.png'); print(f'$OUT/focus_{out}_$S.png', m.size)
P
