#!/bin/bash
# Rend toutes les videos pour un sujet (lancer depuis ~/synthgen)
# usage : video/render_all.sh Svas_03 [fade open explode]
S=${1:-Svas_03}; shift; WHAT=${@:-fade open explode}
M=test_data_synth/video/meshes_$S
export DISPLAY=${DISPLAY_BLENDER:-:1}
for w in $WHAT; do
  case $w in
    fade) blender -b --factory-startup -P video/video_fade.py -- --meshes $M --out video/renders/fade_$S ;;
    open) blender -b --factory-startup -P video/video_open.py -- --meshes $M --out video/renders/open_$S ;;
    explode) for T in Head Skull GM WM Cereb Thal deep_nuclei; do
        blender -b --factory-startup -P video/video_explode.py -- --meshes $M --tissue $T --out video/renders/explode_${T}_$S
      done ;;
  esac
done
