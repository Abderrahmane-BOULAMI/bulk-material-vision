# Bulk Material Vision

**Repérer et segmenter le sable et le gravier** sur des images RGB, de l'audit des données jusqu'à un modèle INT8 prêt à
mesurer sur une cible embarquée. Cas d'usage : aider un engin de manutention à voir le tas à charger ou à décharger.

![Résultats](docs/resultats.png)

## Résultats

Test sur **12 scènes jamais vues** (94 images réelles, 2 vidéos et des photos isolées), 320 x 320, un seul cœur x86.

| Modèle | IoU sable et gravier | IoU matière contre fond | Taille | Temps par image | Mémoire max |
|---|---|---|---|---|---|
| **YOLO11n-seg, fine-tuning** | **63 %** | 70 % | 11,5 Mo | 32 ms | 144 Mo |
| **YOLO11n-seg INT8** | 60 % | 66 % | **3,5 Mo** | **16 ms** | 118 Mo |
| U-Net léger, entraîné de zéro | 45 % | 49 % | 1,6 Mo | 14 ms | 141 Mo |
| U-Net léger INT8 | 44 % | 48 % | 0,6 Mo | 13 ms | 116 Mo |

Choix : **YOLO11n-seg INT8**. Deux fois plus rapide que la version flottante pour 3 points d'IoU perdus. La quantification
n'accélère presque pas le U-Net, déjà fait de convolutions séparables.

## Ce que le projet a appris

![Démonstration](docs/demo.jpg)

**1. Mélanger les images d'une même vidéo trompe.** Les images viennent de vidéos. Réparties au hasard, 16 vidéos se
retrouvent à la fois dans l'entraînement et dans le test, et le modèle affiche **88 %** d'IoU. Sur des scènes vraiment
nouvelles, il fait **63 %**. Le dépôt source propose déjà un découpage par vidéo : je le garde partout, et je n'utilise le
découpage au hasard que pour mesurer cet écart (les deux jeux de test sont donc différents).

**2. La pénombre casse le modèle, et la corriger a un prix.** Ajouter des images simulées en pénombre, poussière et flou à
l'entraînement fait passer l'IoU matière en pénombre de **19 % à 57 %**, et sous la poussière de 53 % à 70 %. Mais ce modèle
**confond bien plus le sable et le gravier** (type exact sur 81 % des pixels de matière trouvés, contre 96 %). Il dit mieux
*où* est le tas, moins bien *ce que c'est*.

**3. Une condition jamais montrée reste un problème.** La boue sur l'objectif, volontairement absente de l'entraînement, ne
profite pas de l'augmentation (49 % puis 47 %).

**4. Les scores de YOLO ne supportent pas une quantification naïve.** La tête mélange des coordonnées (0 à 320) et des scores
(0 à 1) : une seule échelle INT8 les écraserait. Ces derniers calculs restent en flottant.

## Lancer

```bash
pip install -r requirements.txt
python -m pytest -q                                              # 16 tests, sans télécharger les données
python -m bulkseg.demo models/yolo_int8.onnx photo.jpg           # image, dossier ou vidéo .mp4
```

Tout refaire depuis les données (dépôt source d'environ 760 Mo, environ 1 h 30 sur 2 cœurs) :

```bash
python -m bulkseg.train --model yolo --epochs 20 --out runs/yolo_video
python -m bulkseg.train --model yolo --split random --epochs 20 --out runs/yolo_random
python -m bulkseg.train --model yolo --conditions --epochs 14 --out runs/yolo_robust
python -m bulkseg.train --model unet --epochs 25 --out runs/unet_video
python -m bulkseg.evaluate && python -m bulkseg.report
```

## Sur la cible embarquée

L'inférence n'utilise que NumPy, OpenCV et ONNX Runtime, sans PyTorch :

```bash
pip install -r requirements-embedded.txt
python -m bulkseg.benchmark models/yolo_int8.onnx --threads 1    # temps, cadence, mémoire de la machine courante
```

Les temps ci-dessus viennent d'un **processeur x86 de serveur**, pas d'une carte embarquée. Ils varient d'une exécution à
l'autre et devront être mesurés sur la cible réelle.

## Limites et suites

- Un seul site, deux matières. Ni terre ni ensilage : il faudrait des images de chantier et de ferme.
- Le test compte peu de scènes : l'écart entre deux modèles proches n'est pas significatif.
- Les conditions dégradées sont simulées, pas filmées. Le U-Net évalué avait vu la boue simulée : il est donc exclu du test de robustesse.
- À essayer : un modèle pour localiser et un autre pour le type, TensorRT sur Jetson, annotation semi-automatique.

## Organisation

`data.py` audit et découpage par vidéo, `perturb.py` conditions de chantier, `train.py`, `unet.py`, `export.py` ONNX et INT8,
`runtime.py` inférence embarquée, `evaluate.py`, `benchmark.py`, `demo.py`, `report.py`.

## Sources et licences

- Images et annotations : [aggregate_rock and sand](https://universe.roboflow.com/ilovefoods-workspace-qd0ut/aggregate_rock-and-sand),
  utilisateur Roboflow ilovefoods-workspace-qd0ut, licence CC BY 4.0, récupérées via
  [Telotubbies/Aggregate_Project](https://github.com/Telotubbies/Aggregate_Project). Images redimensionnées, masques superposés
  dans `docs/`. Non redistribuées ici.
- Poids de départ : [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), licence AGPL-3.0. Le modèle fourni en
  dérive et suit la même licence : un usage commercial demande une licence Ultralytics ou une autre architecture.
