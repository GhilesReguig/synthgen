# Vidéos 3D des labels (Blender)

Chaîne : label NIfTI full 0,25 mm → remapping torchio → meshes (marching cubes) → rendu Blender EEVEE (mp4 H264).

## 1. Meshes (une fois par sujet, ~13 min sur LE56)

```bash
cd ~/synthgen
env -u PYTHONPATH .venv/bin/python video/make_meshes.py \
   --label test_data_synth/data/labels_full_r025/Svas_03_label_full_r025.nii.gz \
   --csv labelAllen_v1/vascular/RL_All_label_remap.csv \
   --out test_data_synth/video/meshes_Svas_03
```

* couches (`layer_<nom>[_R|_L].npz`) : head, vessels_head, skull, dura, vessels_brain, gm, wm, cereb,
  thal, deep_nuclei, ventricles (tissus m4 = colonne `targetReg_Name`, + dura / vaisseaux /
  ventricules via `Name`). Règles et couleurs : `layer_rules()` dans `make_meshes.py`.
* sous-régions moitié gauche (`sub_<tissu>_L_*.npz`) pour Head Skull GM WM Cereb Thal deep_nuclei.
* lissage : moyenne 2×2×2 pour les grosses structures (0,5 mm) + gaussienne GPU, puis marching cubes.
* `--skip-layers` réutilise les couches déjà calculées.

## 2. Vidéos

```bash
video/render_all.sh Svas_03              # fade + open + 7 explosions
video/render_all.sh Svas_03 fade         # une seule
```

| script | vidéo |
|---|---|
| `video_fade.py` | tête → crâne + vaisseaux → dura transparente + vaisseaux → GM → WM + cervelet → thalamus, noyaux, ventricules, par fondus, caméra en orbite |
| `video_open.py` | mêmes couches, chaque couche s'ouvre en deux (G/D) autour d'un axe dans le cou, les moitiés restent couchées à 90° et se remplissent des moitiés suivantes |
| `video_explode.py --tissue T` | sous-régions gauches du tissu T, transparence légère, explosion radiale depuis le centre de masse sur un tour de caméra |

Sorties dans `video/renders/<video>_<sujet>/` : le `.mp4`, le `.blend` (ouvrable dans Blender pour
retoucher), une copie des scripts et `command.sh` (la commande exacte). Options utiles :
`--res 960 540 --samples 32 --preview 1 200 400` pour tester quelques images en png.

Notes LE56 : le Blender Debian (4.0.2) n'a pas numpy → `blender_common.py` ajoute le site-packages de
`~/synthgen/.venv`. EEVEE a besoin d'un contexte OpenGL : `DISPLAY=:1` (session X locale ; `:50`
plante). Cycles GPU marche aussi (`--engine CYCLES`) mais sans débruiteur.

## Choix validés (retours rrr, 28-29/11/2026) — à appliquer au rendu final

* Tests : planches (une ligne par scène, 6 angles) sur meshes 0,5 mm (`--resample 0.5`), pas de vidéo avant validation.
  Rendu final : tout relancer (`render_all.sh`) quand tous les retours sont faits.
* Cadrage serré, le moins de fond possible ; lumière réduite (déjà dans `camera_rig`).
* Couleurs des couches : WM jaune pâle, crâne légèrement vert (`COLORS` dans `blender_common.py`).
* Écartement : après le repli du crâne, coupure brusque au z du haut des vertèbres (cou coupé, rapprochement G/D,
  saut de caméra, nouveau pivot).
* Explosions (`region_colors.py`, teintes validées) : pastel, nuances proches du ton maître (pas de blanc) ;
  GM une couleur par lobe ; noyaux = couleurs FreeSurfer, non-SIAM m3 en vert ; cervelet gradient dans l'ordre des
  lobules I→X ; thalamus vert clair au centre → foncé à l'extérieur ; WM jaunes/orange/bruns par groupe spatial ;
  crâne : vert/jaune/bleu, muqueuse rose, oreilles jaune-vert vif, vertèbres violet, yeux bleu clair (+ nerf optique) ;
  CSF : ventricules bleus, CSF bleu-rouge (variantes with/without/shell). Head mis de côté.
* L_WM (et L_thalamus) en coque transparente qui disparaît pendant l'explosion.
* Facteurs : planche x0,25 / x0,8 / x1,2 ; crâne x0,25 (défaut `TISSUE_FACTOR`). GM : explosion en 2 temps par défaut
  (lobes x0,8 puis régions x0,4, `--one-stage` pour revenir à 1 temps). Hippocampe/amygdale : option
  `--hippo-amyg-in-nuclei` (dans les noyaux au lieu de la GM), en attente de décision.
* 29/11 (suite) : WM x0,25 sans L_WM, haut du tronc en 3 teintes (mésencéphale ocre, hypothalamus orange-rouge,
  épithalamus/CGL jaune d'or) ; cervelet sans noyaux profonds, gradient plus saturé ; `--tissue subcortical`
  (noyaux + thalamus + hippocampe/amygdale, 2 temps, gradient thalamus centré sur le thalamus) ; ventricules sans
  CSF x0,1 (défauts dans `TISSUE_FACTOR`, `DROP`, `SHELLS`).
* 29/11 soir : WM avec radiations optiques + globe oculaire et nerf optique (couleurs du crâne) ; sous-cortical groupes x0,8 + régions x0,2 ; étiquettes des régions
  sur les planches (`--label-cols 0 3`, colonnes sur les bords, traits de rappel) — en test.
* 29/11 : vidéo mise de côté. Planches de présentation des labels m4 par groupe (`planches_presentation.sh`) :
  Skull, GM (sans hippo/amyg), WM (+ œil, nerf optique), Cereb, CSF, hippo_amyg, Thal, striatum, stn_ru_sn ;
  noyaux en 2 temps groupes x0,8 + régions x0,2 ; STN orange / RU rouge / SN violet ; étiquettes colonnes 1, 4, 6.
* 29/11 nuit : planches « focus » (`planches_focus.sh`) : tout le groupe x0,1 + étiquettes par groupe, structure
  ciblée écartée (étiquettes par région), seulement colonnes 1/4/6 (`--only-label-cols`). Noyaux : thal x0,25,
  hippo/amyg x0,5 (contexte alpha 0,35), striatum + STN/RU/SN x0,25 ; STN/RU/SN = un groupe, variantes de rouge.
  GM : un focus par lobe x0,4, contexte alpha 0,4.
* 30/11 : focus v2 — contexte en place (pas d'écartement), transparent (alpha 0,3), sans étiquettes ; titre du
  focus sur chaque ligne ; flèches masquées si la région est cachée (lancer de rayons, `visible_anchor`).

## Planches de documentation des labels SIAM (03/12/2026)

`doc_planche.py --sets all|GM_frontal ... --out video/doc/<S>` : un PNG par région du modèle SIAM (GM lobe par lobe,
lobe seul affiché ; GM_hippo_amyg ; WM ; Cereb ; Thal ; deep_nuclei ; CSF ; Skull ; Head), 3 vues étiquetées choisies
automatiquement (48 angles candidats, glouton sur la couverture des sous-structures visibles puis écart ≥ 60°),
ou `--views az el ...`. Grosses régions englobantes en transparence (`SETS`, `SHELL_ALPHA`). Un seul groupe affiché →
teintes étalées autour de la couleur du groupe (`spread_colors`). Meshes complets : `make_meshes.py --all-labels`
(air du crâne, dura et vaisseaux du CSF). Final : refaire sur meshes 0,25 mm.
* 03/12 : planche GM unique `--sets GM` (doc_GM.png) : ligne 1 GM complète étiquetée par lobe (vues 90/10, 270/10,
  180/-70), puis frontal, pariétal, temporal, occipital, limbique + insula + hippocampe + amygdale ; teintes étalées
  par groupe (étendue min(0,36, 0,05 x nb régions)), couleurs cohérentes entre lignes.
* 03/12 : étiquettes `num:nom` (numéro du label dans le dataset.json du modèle de région SIAM v0.4, avant fusion,
  `--siam-regions`) ; crâne 2 vues imposées (270/-30 et 90/-30, `VIEWS`) ; cadrage corrigé pour élévation négative.
* 03/12 : `--label-style num` (défaut) : numéro seul sur les vues + colonne de légende `num : nom` triée par numéro
  (pastille couleur) ; `--label-style full` pour `num:nom` sur les vues.
* 03/12 : GM teintes intermédiaires par lobe (`--hue-span-max 0.18 --hue-span-per-region 0.025`) ; légende 640 px.
* 03/12 : numéros posés à la sortie de la silhouette (alpha), traits courts (`draw_labels_near`) ; recadrage auto sur la silhouette (`autocrop`, `--pad 0.12`).
* 03/12 : étiquettes = numéro en gros dans un cartouche gris posé sur la structure, sans flèche (`draw_labels_on`) ; pad 0,03 ; titre de légende 'Left <jeu> labels' ; GM couleurs 0,36/0,05 + écartement x0,2 dans les lignes de lobe (`--gm-expand`).
* 03/12 : vues recadrées en largeur (largeur = forme de l'objet), légende ajustée au texte et au milieu si 2 vues ; GM couleurs = focus (rc.assign_colors) ; titres = nom du lobe ; hippo/amyg sans étiquette dans Limbic/Insula + ligne finale Hippocampus/Amygdala x0,5.
* 03/12 pm : GM nuances ±0,14 luminosité / ±0,035 teinte ; 1re ligne vues latérale, inférieure, médiale ; vues auto triées depuis az 90 ; titres anglais 'Left <X>' + 'N labels'. Crâne validé.
* 03/12 pm : toutes les régions refaites (titres anglais) ; noms renommés dans les dataset.json (thalamus : retroinsular -> reuniens 10, ventrolateral temporal neocortex -> ventral lateral nucleus 18) récupérés par numéro via les .bak.
* 03/12 pm : GM mêmes vues fixes pour toutes les lignes (90/10, 180/-70, 270/10).
* 03/12 pm : validés Skull, GM, Cereb, Thal. Hippo/amyg vues (45,15),(30,-55),(270,10) ; CSF 2 vues (auto + opposée) ; WM vue 1 tout + étiquette 18 seule, vues 2-3 auto sans L_WM (`VIEWS` accepte (az,el,opts), {'auto':n,'hide':[...]}, 'opposite') ; anciens noms par défaut, `--new-names` pour les noms des dataset.json.
* 03/12 soir : tables SIAM à jour (~/SIAM/SIAMpred/vascular_All_label_remaps.csv, `--labels-csv`) : noms corrigés par défaut (`--old-names` sinon, mapping par numéro de label ancien CSV -> nouveau), lobes GM lus dans Lobes_Name (`rc.lobes_from_csv`, env SIAM_LABELS_CSV). GM et Thal refaits.
* 03/12 nuit : prédictions SIAM v0.4 (GM_allen, GM_AssN) sur test_data_synth/data/Svas_03_acpc_T2.nii.gz (0,5 mm, fourni par rrr)
  -> test_data_synth/siam_Svas_03_T2/ (run_siam.sh). Meshes des prédictions : make_meshes_pred.py (valeurs = numéros
  dataset.json) -> test_data_synth/video/meshes_pred_T2_GM_{allen,AssN}. Planches : doc_planche.py --sets GM
  --labels-csv <allen|vascular>_All_label_remaps.csv --siam-glob '*GM_allen*'|'*GM_vascular*' --tag ...
  -> video/doc/Svas_03_T2_GM_{allen,AssN}/doc_GM.png. Image synthétique T1 de test : make_synth_t1.py.

## doc_explore.py (04/12/2026) — exécutable des vues de doc

`env -u PYTHONPATH .venv/bin/python video/doc_explore.py -i <labels.nii.gz> -reg all|GM|GM_frontal|WM|... -nbview n -extension 0.2 -o <dossier>`
1) meshes des sous-régions (table SIAM `--csv`, vascular par défaut ; cache `<out>/meshes`, `--res 0.5`) ;
2) rendu Blender relancé automatiquement (défaut Cycles CPU, `--engine EEVEE` avec GPU + DISPLAY).
Sorties par ligne : `<ligne>_v<k>_az<angle>.png/.svg` (n vues azimut 0→180°, élévation `--elev`) + `<ligne>_legend.png/.svg`.
Lignes : GM_global, GM_frontal/parietal/temporal/occipital, GM_limbic_insula, GM_hippo_amyg (x2,5), WM_global, WM, Cereb,
Thal, deep_nuclei, CSF, Skull, Head (`ROWS`). Svas_03 training : video/doc_explore/Svas_03 (16 min, CPU).
* 05/12 : doc_explore `-elev` (0 sagittal, 90 vue du haut), vues `az_k = az_start + k*az_span/nbview` (180° en n pas),
  `-texture` / `--texture-map 'GM=noise_bump,...'` / `--texture-scale` / `--texture-strength` (bc.apply_texture, 12 textures
  procédurales). Test : texture_test.py -> video/doc_explore/texture_test_Svas_03/texture_test.png (8 tissus x 3 textures).
* 05/12 pm : textures v2 (cells_fine, cells_large, skin_strong, skin_wrinkle, porous, ivory ; glass : niveau = strength) ; test texture_test2.py -> video/doc_explore/texture_test2_Svas_03/ (ventricules glass 0.5/0.75/0.95 + choroïdes rouges, crâne jaunâtre marble/porous/ivory, tête skin x3, cells x3 pour GM/Cereb/Thal/noyaux). Choix rrr : glass ventricules, skin tête, cells GM/Cereb/Thal/noyaux.
* 05/12 soir : textures retenues (glass 0,75 ventricules, ivory crâne, skin_strong tête, cells_large GM, cells cervelet,
  cells_fine thal/noyaux). sequence_planche.py : plan séquence (droite bascule, gauche -> transparente, coupe du cou
  après le crâne, thal+noyaux ensemble, ventricules à la fin), 10 vues/ligne (t = k/9, az = k*36) ->
  video/doc_explore/sequence_Svas_03/sequence_planche.png. Correction video_open.py : charnières des couches
  après la coupure créées au pivot haut (plus de saut vertical).
* 06/12 : sequence_planche.py --az-path ('c A' alterné par ligne, 'c A c' aller-retour, '0 360 1' tour), défaut 7 vues 30 -> -30 ; cervelet bouge avec la GM ; sortie sequence_Svas_03_v2.
* 06/12 pm : cervelet séparé (après WM) ; --continue-after 2 (rotation continue après la dura) ; mode --video (4 s/couche, cadrage lissé, handler frame_change_pre) ; test EEVEE 960x540 -> video/renders/sequence_Svas_03_test/sequence.mp4 (28 min).
* 06/12 soir : 3,2 s/couche, --reverse-at 5 (dernier changement de sens au cervelet), zoom final sur les ventricules ; test -> video/renders/sequence_Svas_03_test2/sequence.mp4. Final prévu en Cycles.
* 06/12 nuit : sans coupure du cou par défaut (--cut sinon) ; cadrage par ligne : zoom avant 1 s sur les structures debout (--zoom-in), puis recul vers tout (--zoom-out-max 1.0 0.3), serré à partir du cervelet (--zoom-tight-from 5) ; test -> video/renders/sequence_Svas_03_test3/.
* 06/12 nuit (2) : zoom = recul seulement ligne 1, puis zoom avant cumulatif en début de ligne (--zoom-steps 0.9 0.9 0.96 0.96 0.72 0.85 0.85), centre sur les structures debout ; test -> video/renders/sequence_Svas_03_test4/.
* 06/12 nuit (3) : correction --no-cut (meshes coupés utilisés par erreur) ; --zoom-in 0 = zoom lent sur toute la ligne (défaut) ; test -> video/renders/sequence_Svas_03_test5/ (commande dans command.sh).
* 06/12 : sequence_planche.py --vent-glass (transmission ventricules), --vent-alpha, --dura-alpha.
* 06/12 : sequence_planche.py --preview (EEVEE 640x360, 4 samples, 10 fps, sans texture) + meshes 1 mm test_data_synth/video/meshes_Svas_03_r10 (make_meshes --resample 1.0 --skip-sub) : aperçu en 3 min ; --no-texture.
* 07/12 : sequence_planche.py défauts --zoom-steps 0.9 0.9 0.9 0.9 0.72 0.85 0.85, fin sur la vue de face (--no-end-front).
  rewind.py (coupe + rembobinage, imageio-ffmpeg installé dans .venv) : renders/sequence_Svas_03_final/make_rewind.sh.
  region_explode_video.py : une vidéo d'explosion par région (Skull, GM 2 temps, WM bloc à gauche, CSF bloc à gauche,
  subcortical 2 temps, Cereb), objets tournants / caméra fixe ; aperçus renders/explode_preview/run_all.sh.
* 07/12 pm : region_explode_video.py : WM depuis le centre (WM à gauche, reste à droite, --sep 0.9) ; CSF ventricules au centre, CSF à gauche, dura+vaisseaux à droite (--sep 1.05, --factor 0.12) ; subcortical hippo et amyg en groupes distincts ; --explode-groups / --explode-regions / --group-factor / --region-factor / --sep.
* 07/12 soir : region_explode_video.py textures du film des tissus, extension vue fixe 3 s puis rotation 4 s avec contraction sur le dernier quart (--rotate, --retract-frac), translation 1 s avant pour WM/CSF/Skull ; cervelet = groupe de la GM ; Skull = tête gauche (peau transparente, œil verre, muscle œil fibres 20 %, nerf optique, vaisseaux) / crâne centre / tête droite (BodyOther, Muscles_Superior, CSF/Dura/WM head) ; -final (Cycles 128, 1920x1080, 30 fps).
* 07/12 nuit : minutage translation 1 s, extension 2 s, rotation 180° en 4 s (--turns 0.5), contraction vue fixe 2 s (--retract) ; tête : œil/muscle/nerf à droite, Muscles_Superior et BodyOther deux roses chair cells_fine.
* 08/12 : rendu final des explosions (renders/explode_final/run_final.sh, 22:52 -> 05:39) : Skull, GM, WM, CSF, subcortical en 1080p30 Cycles 128.

## Comment lancer les scripts (rappel)
* Scripts Blender (video_*.py, sequence_planche.py, region_explode_video.py, doc_planche.py, texture_test*.py) :
  `cd ~/synthgen && DISPLAY=:1 blender -b --factory-startup -P video/<script>.py -- <options>` (aide : `-- --help`).
* Scripts python (make_meshes.py, make_meshes_pred.py, make_synth_t1.py, doc_explore.py, rewind.py) :
  `cd ~/synthgen && env -u PYTHONPATH .venv/bin/python video/<script>.py <options>`.
* 08/12 : region_explode_video.py -rotation-time (durée de la rotation, alias --rotate) et --rotation-acceleration ACC (vitesses v / ACC*v / v par tiers, durée totale conservée ; sans l'option : démarrage/arrêt en douceur).
* 10/12 : merge_video.py (concaténation : -first_video, --cut_first, --rewind, --add_video a,b,c, -add_fusion, --title) ; renders/sequence_Svas_03_final/run_merge.sh -> merged.mp4 (77 s).
