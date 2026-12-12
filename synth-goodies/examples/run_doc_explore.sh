#!/bin/bash
# Vues 3D étiquetées des labels SIAM (meshes + rendu Blender), 20 vues sur 360°.
# Lancer depuis la racine de synthgen.
PY=${PY:-$HOME/synthgen/.venv/bin/python}
LABEL=${LABEL:-test_data_synth/data/labels_full_r025/Svas_03_label_full_r025.nii.gz}
OUT=${OUT:-test2}
export SYNTHGEN_SITE=${SYNTHGEN_SITE:-$PWD/.venv/lib/python3.12/site-packages}
env -u PYTHONPATH "$PY" synth-goodies/video/doc_explore.py -i "$LABEL" -nbview 20 -extension 0.1 -o "$OUT" --az-span 360
