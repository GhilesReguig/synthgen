#!/bin/bash
# Film des tissus (plan séquence fondu + ouverture), rendu final Cycles 1080p (~8 h sur LE56).
# Lancer depuis la racine de synthgen. Les meshes viennent de synth-goodies/video/make_meshes.py.
MESHES=${MESHES:-test_data_synth/video/meshes_Svas_03}
OUT=${OUT:-video/renders/sequence_Svas_03_final}
# le python de Blender n'a pas numpy : site-packages du venv synthgen
export SYNTHGEN_SITE=${SYNTHGEN_SITE:-$PWD/.venv/lib/python3.12/site-packages}
DISPLAY=${DISPLAY_BLENDER:-:1} blender -b --factory-startup -P synth-goodies/video/sequence_planche.py -- \
  --meshes "$MESHES" --out "$OUT" \
  --zoom-steps 0.9 0.9 0.9 0.9 0.72 0.85 0.85 \
  --video --engine CYCLES --samples 128 --tile 1920 1080 --smooth 9 --vent-glass 0.9
