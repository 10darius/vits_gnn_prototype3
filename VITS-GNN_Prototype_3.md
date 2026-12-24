# VITS-GNN Prototype 3

VITS-GNN Prototype 3 est une extension expérimentale de VITS pour étudier l’utilisation de graphes textuels dans la synthèse vocale multilingue.

Le prototype ajoute un module GNN optionnel dans l’encodeur textuel de VITS. Il prend en charge des expériences en anglais, français et Ghomala’, avec des graphes de dépendances syntaxiques pour les langues disposant d’un modèle spaCy et des graphes séquentiels pour les langues peu dotées.

Cette copie contient le code expérimental, les configurations, les scripts de préparation et une partie des données graphiques déjà produites. Les corpus audio complets, les environnements Python et les gros checkpoints ne sont pas inclus dans le dépôt Git. La vérification de reproductibilité du 23 décembre 2026 a toutefois détecté deux modules Python requis mais absents de cette archive : `data_utils.py` et `mel_processing.py`. L’entraînement ne peut donc pas encore être relancé à partir de cette copie seule.

## Objectif

L’objectif est de comparer une même architecture VITS dans deux conditions :

```text
VITS baseline
VITS + GNN
```

Le GNN reçoit des représentations textuelles ou phonémiques et exploite un graphe construit à partir du texte. Les deux conditions doivent utiliser exactement le même corpus, les mêmes filelists, le même split, la même seed, le même nombre d’époques et les mêmes paramètres d’inférence.

Le prototype est expérimental. Une configuration GNN ne doit pas être déclarée meilleure à partir d’une seule métrique, d’un seul audio ou d’un entraînement plus long que celui du baseline.

## Architecture

Le pipeline VITS utilisé par ce prototype est :

```text
texte
  ↓
cleaners et symboles
  ↓
TextEncoder VITS
  ├── baseline : représentation textuelle standard
  └── GNN : représentation graphique projetée vers les phonèmes
  ↓
prior encoder
  ↓
stochastic duration predictor
  ↓
Monotonic Alignment Search
  ↓
posterior encoder
  ↓
flow
  ↓
decoder adversarial
  ↓
waveform
```

Le GNN est intégré dans `models.py`. Les informations graphiques sont chargées par les classes spécialisées de `data_utils.py` et transmises au générateur depuis `train_ms.py`.

## Variantes incluses

### Baseline

La baseline utilise le pipeline VITS sans données graphiques :

```json
"data": {
  "gnn_data_dir": null
}
```

Exemples :

```text
configs/baseline_en.json
configs/baseline_fr.json
configs/baseline_gh.json
configs/baseline_bbj_20epochs.json
configs/case_no-spk_no-lang_baseline.json
```

### Fusion GNN par concaténation

La variante `gnn_concat` calcule des représentations graphiques, les projette vers les positions phonémiques et les concatène aux représentations de l’encodeur textuel.

Exemples :

```text
configs/gnn_concat_en.json
configs/gnn_concat_fr.json
configs/gnn_concat_gh.json
configs/gnn_concat_bbj1.json
configs/gnn_concat_bbj12.json
configs/gnn_concat_bbj_20epochs.json
```

Paramètres principaux :

```json
"gnn": {
  "gnn_hidden": 64,
  "gnn_layers": 2,
  "gnn_in_dim": 768,
  "fusion_type": "concat"
}
```

### Fusion GNN par gate

La variante `gnn_gate` utilise une porte apprise pour contrôler la contribution des caractéristiques graphiques :

```text
concat = [représentation phonémique ; représentation graphique]
gate = sigmoid(Conv1d(concat))
graph_features = graph_features × gate
sortie = [représentation phonémique ; graph_features]
```

Exemples :

```text
configs/gnn_gate_en.json
configs/gnn_gate_en1.json
configs/gnn_gate_fr.json
configs/gnn_gate_fr_temp.json
configs/gnn_gate_gh.json
```

## Graphes utilisés

Le script `create_gnn_data_modified.py` fournit deux modes.

### Graphe de dépendances

Pour l’anglais et le français, les dépendances syntaxiques sont obtenues avec spaCy :

```text
anglais : en_core_web_sm
français : fr_core_news_sm
```

Le pipeline est :

```text
texte
  → tokens spaCy
  → dépendances entre mots
  → phonémisation
  → alignement mots-phonèmes
  → projection du graphe vers les phonèmes
```

### Graphe séquentiel

Pour le Ghomala’ ou une langue sans parseur syntaxique fiable, le script construit un graphe de voisinage local. Une fenêtre `k=2` est utilisée dans le code fourni.

Ce graphe représente la proximité séquentielle des unités. Il ne constitue pas une analyse syntaxique.

## Contenu du dépôt

```text
.
├── attentions.py
├── commons.py
├── create_gnn_data_modified.py
├── losses.py
├── models.py
├── modules.py
├── monotonic_align/
├── preprocess.py
├── train_ms.py
├── transforms.py
├── utils.py
├── text/
├── configs/
├── configs1/
├── config0/
├── filelists/
├── processed_gnn_data_bbj_2026/
└── README.md
```

La base VITS est documentée par les références publiques indiquées à la fin de ce fichier.

## État de reproductibilité vérifié

Un test de reproduction a été exécuté directement depuis cette copie le 23 décembre 2026.

Résultats :

- les scripts principaux et les configurations citées existent partiellement ;
- `train_ms.py` importe `data_utils.py` et `mel_processing.py`, mais ces deux fichiers sont absents de l’archive ;
- `text/symbols_multilingual_improved.py` contient une erreur de syntaxe dans sa table de caractères ;
- PyTorch et PyTorch Geometric ne sont pas installés dans l’environnement de test ;
- les commandes `--help` de l’entraînement et de génération GNN ne peuvent donc pas encore démarrer ;
- aucun entraînement, téléchargement de corpus ou modification de l’archive originale n’a été effectué.

En conséquence, le dépôt est actuellement un snapshot de travail documenté, mais pas encore un paquet entièrement reproductible. Avant toute publication scientifique, il faut restaurer ou réécrire les deux modules manquants, corriger le fichier de symboles et ajouter un environnement verrouillé avec les versions de PyTorch, CUDA et PyTorch Geometric.

## Prérequis

Le prototype a été conçu pour PyTorch et fonctionne principalement avec :

- Python 3.8 pour l’entraînement GPU sous Windows ;
- PyTorch avec une version CUDA compatible avec le pilote installé ;
- PyTorch Geometric ;
- spaCy ;
- `en_core_web_sm` ;
- `fr_core_news_sm` ;
- NumPy, SciPy, librosa, soundfile et tqdm ;
- TensorBoard ;
- Cython pour compiler `monotonic_align`.

La version CUDA ne doit pas être choisie indépendamment du pilote NVIDIA. Vérifier d’abord l’environnement :

```bash
python --version
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

## Installation Linux

```bash
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Installer ensuite les versions de PyTorch et PyTorch Geometric compatibles avec votre version de Python et votre pilote CUDA.

Installer spaCy et ses modèles :

```bash
python -m pip install spacy
python -m spacy download en_core_web_sm
python -m spacy download fr_core_news_sm
```

Installer les autres dépendances usuelles du pipeline VITS :

```bash
python -m pip install numpy scipy librosa soundfile tqdm tensorboard cython
```

Compiler le module MAS :

```bash
cd monotonic_align
python setup.py build_ext --inplace
cd ..
```

## Installation Windows avec conda

Créer ou utiliser un environnement Python 3.8 :

```powershell
conda create -n vitsgnn38 python=3.8
conda activate vitsgnn38
python -m pip install --upgrade pip
```

Vérifier le GPU :

```powershell
nvidia-smi
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

Installer spaCy et les modèles :

```powershell
python -m pip install spacy
python -m spacy download en_core_web_sm
python -m spacy download fr_core_news_sm
```

Installer les dépendances audio et de suivi :

```powershell
python -m pip install numpy scipy librosa soundfile tqdm tensorboard cython
```

Compiler MAS :

```powershell
cd monotonic_align
python setup.py build_ext --inplace
cd ..
```

Pour une carte graphique avec 4 Go de mémoire, commencer avec :

```json
"batch_size": 1,
"fp16_run": false
```

Réduire `segment_size` si une erreur de mémoire GPU apparaît. Cette modification doit être appliquée de manière identique au baseline et au GNN lorsque les deux systèmes sont comparés.

## Préparation des filelists

Les filelists utilisent le format VITS. Une ligne contient généralement :

```text
chemin/vers/audio.wav|speaker_id|langue|texte
```

Selon la configuration, le champ speaker peut être absent ou neutralisé. Vérifier dans le JSON utilisé :

```json
"data": {
  "training_files": "...",
  "validation_files": "...",
  "text_cleaners": ["..."],
  "n_speakers": 0
}
```

Avant l’entraînement, vérifier :

- que tous les WAV existent ;
- que les fichiers sont lisibles ;
- que la fréquence d’échantillonnage est cohérente ;
- que les canaux audio sont cohérents ;
- que les textes ne contiennent pas de symboles absents du vocabulaire ;
- que les diacritiques tonals Ghomala’ sont conservés ;
- que train et validation ne contiennent pas les mêmes fichiers ;
- que le nombre de locuteurs déclaré correspond au protocole choisi.

Un `speaker_id` ne doit pas être interprété comme une identité humaine certaine si le corpus ne fournit pas cette garantie.

## Prétraitement VITS

Afficher les options disponibles :

```bash
python preprocess.py --help
```

Exemple pour un corpus anglais prétraité :

```bash
python preprocess.py \
  --out_extension cleaned1 \
  --text_index 1 \
  --filelists filelists/ljs_audio_text_train_filelist.txt \
              filelists/ljs_audio_text_val_filelist.txt \
  --text_cleaners english_cleaners3
```

Adapter les filelists et le cleaner à la langue utilisée.

## Génération des données GNN

### Anglais : dépendances spaCy

```bash
python create_gnn_data_modified.py \
  --config configs/gnn_concat_en.json \
  --output_dir processed_gnn_data_en \
  --graph_type dependency
```

### Français : dépendances spaCy

```bash
python create_gnn_data_modified.py \
  --config configs/gnn_concat_fr.json \
  --output_dir processed_gnn_data_fr \
  --graph_type dependency
```

### Ghomala’ : graphe séquentiel

```bash
python create_gnn_data_modified.py \
  --config configs/gnn_concat_gh.json \
  --output_dir processed_gnn_data_bbj \
  --graph_type sequential
```

Chaque fichier `.pt` produit contient généralement :

```text
phoneme_ids
 graph_data
 alignment_map
```

Le champ `alignment_map` relie les unités phonémiques aux nœuds correspondant aux mots.

## Smoke test baseline

Commencer par un entraînement court dans un dossier de logs neuf :

```bash
python train_ms.py \
  -c configs/baseline_en_demo.json \
  -m baseline_en_demo
```

Exemple français :

```bash
python train_ms.py \
  -c configs/baseline_fr_temp.json \
  -m baseline_fr_temp
```

Exemple Ghomala’ :

```bash
python train_ms.py \
  -c configs/baseline_gh.json \
  -m baseline_gh
```

Vérifier que le processus crée les logs et checkpoints attendus avant de lancer une expérience longue.

## Entraînement avec GNN concaténation

```bash
python train_ms.py \
  -c configs/gnn_concat_en.json \
  -m gnn_concat_en
```

Français :

```bash
python train_ms.py \
  -c configs/gnn_concat_fr.json \
  -m gnn_concat_fr
```

Ghomala’ :

```bash
python train_ms.py \
  -c configs/gnn_concat_gh.json \
  -m gnn_concat_gh
```

## Entraînement avec GNN gate

```bash
python train_ms.py \
  -c configs/gnn_gate_en.json \
  -m gnn_gate_en
```

Français :

```bash
python train_ms.py \
  -c configs/gnn_gate_fr.json \
  -m gnn_gate_fr
```

Ghomala’ :

```bash
python train_ms.py \
  -c configs/gnn_gate_gh.json \
  -m gnn_gate_gh
```

## TensorBoard

Lancer TensorBoard :

```bash
tensorboard --logdir logs
```

Sous Windows :

```powershell
python -m tensorboard.main --logdir logs
```

Les éléments à contrôler sont :

- pertes générateur et discriminateur ;
- perte mel ;
- perte KL ;
- alignement MAS et attention ;
- mel réel et mel généré ;
- audios de validation ;
- normes de gradients ;
- temps par itération ;
- saturation et quasi-silence.

## Protocole de comparaison baseline/GNN

Une comparaison scientifique doit respecter les conditions suivantes :

- même corpus ;
- mêmes filelists ;
- même split train/validation/test ;
- même seed ;
- même nombre d’époques ;
- même `global_step` ;
- même batch size ;
- même `segment_size` ;
- mêmes cleaners ;
- même nombre de symboles ;
- mêmes coefficients de pertes ;
- mêmes paramètres audio ;
- mêmes textes de test ;
- mêmes paramètres d’inférence.

Les configurations historiques incluses dans `configs/` ont été créées à des moments différents. Elles peuvent donc avoir des nombres d’époques, des tailles de vocabulaire ou des chemins de données différents. Elles doivent être harmonisées avant une comparaison finale.

Créer un dossier par expérience :

```text
experiments/
└── english_matched_YYYYMMDD/
    ├── baseline.json
    ├── gnn.json
    ├── manifest.json
    ├── logs/
    ├── checkpoints/
    ├── audio/
    └── metrics/
```

Ne pas réutiliser le même `model_dir` pour deux conditions différentes.

## Audit audio

Pour chaque sortie audio, mesurer et archiver :

- fréquence d’échantillonnage ;
- durée ;
- RMS ;
- amplitude maximale ;
- fraction quasi nulle ;
- fraction proche du clipping ;
- F0 ;
- fraction voisée ;
- centroïde spectral ;
- bande passante ;
- roll-off ;
- distance MFCC-DTW lorsque la référence est disponible.

Un audio quasi silencieux, saturé ou dominé par du bruit ne peut pas servir à conclure à une amélioration de la prosodie.

## Reproductibilité et sauvegarde

Conserver pour chaque expérience :

- le fichier JSON exact utilisé ;
- le hash du commit Git ;
- le hash du dataset ou de l’archive ;
- les filelists ;
- la seed ;
- la version de Python ;
- la version de PyTorch ;
- la version CUDA ;
- le GPU ou le mode CPU ;
- les logs TensorBoard ;
- les checkpoints ;
- les audios ;
- les métriques CSV/JSON ;
- les erreurs rencontrées.

Avant une modification importante :

```bash
git status
git add .
git commit -m "snapshot: before experiment"
git tag before-<description>
```

Les datasets, checkpoints, logs volumineux et secrets ne doivent pas être poussés dans Git. Utiliser un stockage externe ou Git LFS si nécessaire.

## Limites connues

- Le graphe Ghomala’ est séquentiel ou local ; il ne s’agit pas d’une analyse syntaxique.
- Le modèle spaCy français est utilisé comme outil de tokenisation de secours pour le Ghomala’ dans certaines branches du script.
- La qualité du `speaker_id` dépend entièrement des métadonnées du corpus.
- Toutes les configurations historiques ne sont pas comparables directement.
- Le dépôt ne fournit pas automatiquement les corpus audio complets ni les checkpoints.
- Une exécution complète nécessite de vérifier les versions de PyTorch, CUDA et PyTorch Geometric.
- Le script `train_ms.py` est le lanceur principal conservé dans cette archive.
- L’inférence et l’évaluation doivent utiliser des checkpoints explicitement identifiés et des textes de test conservés.

## Provenance

Cette version provient de l’archive utilisateur :

```text
vits-gnn_prototype3.zip
SHA-256 : c5d2aa923b2714b3e1ed4cdcbedacc3fbe2a4a5ba7b543762c176f8332ecd20c
```

Le prototype est basé sur VITS. Les références publiques utilisées sont indiquées ci-dessous.

## Références

- VITS : https://github.com/jaywalnut310/vits
- VITS multilingue de référence : https://github.com/MofasJang/vits_multilingual
- spaCy : https://spacy.io/
- PyTorch Geometric : https://pytorch-geometric.readthedocs.io/
- Article VITS : https://arxiv.org/abs/2106.06103
