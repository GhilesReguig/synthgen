# synth-goodies

Outils annexes au pipeline synthgen, séparés du fil principal : vidéos et planches 3D des labels
(Blender). Dernière version (12/12/2026) des scripts de `~/synthgen/video/` sur LE56. Aucun média ni donnée.

## Contenu

- `video/` : chaîne label NIfTI 0,25 mm → meshes (marching cubes) → rendu Blender → mp4 / planches.
  Détail des vidéos et des choix de rendu validés dans `video/README.md`.
  - `blender_common.py` (caméra, lumière, couleurs, textures), `region_colors.py` (couleurs des sous-régions).
  - `make_meshes.py`, `make_meshes_pred.py` : meshes par couche / sous-région.
  - `sequence_planche.py` : film des tissus (plan séquence) ; `doc_explore.py`, `doc_planche.py` : vues étiquetées pour la doc.
  - `video_fade.py`, `video_open.py`, `video_explode.py`, `region_explode_video.py` : vidéos ; `merge_video.py`, `rewind.py` : montage.
  - `make_synth_t1.py`, `texture_test*.py`, `*.sh` : utilitaires et planches de test.
- `planches/zoom_cortex.py` : planche zoom cortex des tests de déformation WM (les autres planches sont dans `prototypes/`).
- `examples/` : deux scripts de lancement, à lancer depuis la racine de synthgen :
  `run_sequence_planche.sh` (film des tissus) et `run_doc_explore.sh` (vues de doc). Chemins en variables en tête.

## Dépendances

- Blender 4.0.2 (Debian, `bpy`) ; son python n'a pas numpy : exporter `SYNTHGEN_SITE` = site-packages du
  venv synthgen (fait dans les exemples).
- venv synthgen (python 3.12) : numpy, torch, scipy, scikit-image, pandas, nibabel, pillow, imageio + imageio-ffmpeg.
- EEVEE a besoin d'un contexte OpenGL : `DISPLAY=:1` sur LE56 ; Cycles sinon (`--engine CYCLES`).
- CSV de référence des labels SIAM : `~/SIAM/SIAMpred/vascular_All_label_remaps.csv` (option `--csv`).

Les docstrings et `*.sh` de `video/` citent encore l'ancien chemin `video/...` : remplacer par `synth-goodies/video/`.
