# Diffusion_FashionMNIST · Projet 4
Version 2 indépendante. U-Net conditionnel entraîné de zéro sur 20 000 exemples équilibrés. Les dix [notebooks](notebooks/) contiennent le code, les graphiques et les observations de l’exécution locale. Voir [suivi](PROJECT_STATUS.md) et [tableau complet](results/comparisons/final.csv).

## Résultats GPU
RTX 5060 Laptop, Python 3.12.10, PyTorch 2.7.1 CUDA 12.8. Moyenne et écart-type sur trois lots de 25 après un lot de chauffe, graines 42 à 44. Mesure de qualité distincte sur 500 images par configuration, graines 142 à 161, cinq exemples de chacune des cinq classes par lot.

| Méthode, guidage 1 | Temps du lot (s) | Gain | Classe correcte | FID adapté ↓ | Diversité |
|---|---:|---:|---:|---:|---:|
| DDPM 1000 | 2,803 ± 0,018 | 1 | 96,8 % | 2,79 | 7,69 |
| DDIM 25 | 0,069 ± 0,008 | 40,4 | 95,4 % | 4,86 | 8,17 |
| DDIM 10 | 0,026 ± 0,001 | 107,2 | 95,0 % | 7,33 | 7,40 |

DDIM 25 arrive premier selon le rang moyen pondéré. Le respect de classe compte double. Le temps, la distance au voisin réel de même classe, le FID adapté et l’écart à la diversité réelle de 8,35 comptent chacun une fois. DDPM garde la meilleure fidélité. À 50 pas, les guidages 1, 2, 3, 5 et 7 donnent 94 %, 64,8 %, 29,6 %, 5,6 % et 0,4 %. Un fort guidage produit des artefacts visibles. Les scores du CNN restent des approximations. Seul un entraînement du générateur a été évalué.

![Comparaison de neuf trajectoires](results/figures/comparison.png)

## VS Code
Ouvrir le dossier qui contient ce README. Choisir .venv/Scripts/python.exe et le noyau Fashion-MNIST v2 (CUDA). L’environnement local est déjà prêt. Pour ouvrir la démo sous Windows sans activer le venv, utiliser `.\.venv\Scripts\python.exe -m demo.app`. Ouvrir l’adresse locale indiquée. [Mode d’emploi](demo/README.md).

## Installation propre
Python 3.12. Dans PowerShell depuis cette racine

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --sys-prefix --name fashion-v2 --display-name "Fashion-MNIST v2"
```

Sous Linux utiliser python3 -m venv .venv puis source .venv/bin/activate. Pour une installation CPU remplacer cu128 par cpu. Les tests courts et l’inférence fonctionnent sur CPU. La commande complète vérifie CUDA. La limite est le minimum entre 85 % de la mémoire de la carte et 11 Gio pour l’allocateur PyTorch. Les autres processus et le contexte CUDA restent hors de cette mesure.

## Reproduction
Depuis la racine avec le venv actif

```bash
python data/download_data.py
python -m pytest -q
python -m src.train
python -m src.train --full
python -m src.benchmark
python -m src.evaluate
python run_notebooks.py
python -m demo.app
```

La première commande d’entraînement vérifie deux lots et écrit dans checkpoints/smoke/. La deuxième lance les 20 époques uniquement pour une nouvelle expérience décidée par l’utilisateur. En cas d’interruption utiliser `python -m src.train --full --resume`. Sur ce poste les 20 époques sont déjà terminées. La validation fixe sélectionne best_model.pth. L’état de reprise est last_model.pth. Après un changement de poids, relancer benchmark puis evaluate avant les carnets. Les scripts remplacent leurs propres résultats. Archiver une expérience avant de changer de matériel. Les carnets lisent les mesures existantes lorsqu’elles sont présentes. Exécuter un carnet isolé avec `python run_notebooks.py 8`. Les carnets 06 à 10 nécessitent le modèle v2.

## Récupération des poids
Les poids sont locaux et exclus du dépôt. Demander à l’équipe une copie privée des fichiers de checkpoints/ puis vérifier leurs [SHA-256](docs/SHA256.txt) avec Get-FileHash checkpoints/*.pth. Aucun lien de téléchargement public. Seul best_model.pth est nécessaire pour générer. L’évaluation réentraîne le petit classificateur. Un nouvel entraînement peut donner des empreintes différentes.

## Colab ou Kaggle
Copier la racine dans /content/Diffusion_FashionMNIST ou /kaggle/working/Diffusion_FashionMNIST en conservant src et configs. Sélectionner un GPU, activer Internet pour les données ou copier les quatre archives dans data/raw. Démarrer dans le dossier copié avec %cd. Garder torch et torchvision préinstallés ensemble. Installer les autres bibliothèques manquantes avec %pip install pyyaml psutil pandas matplotlib scikit-learn nbclient. Exécuter les commandes ci-dessus précédées de ! ou ouvrir les carnets dans l’ordre. Le carnet 05 permet un lancement explicite avec FULL=True. Sauvegarder checkpoints et results sur un stockage persistant. Ces plateformes n’ont pas été testées ici.

## Documentation
[Données](data/DATA_CARD.md) · [Modèle](docs/MODEL_CARD.md) · [Éthique](docs/ETHICS.md) · [Licences](docs/LICENSES.md) · [Tickets à ouvrir](docs/ISSUES.md)

Le dépôt est local. Contrôler git status et git diff --cached avant tout partage. Chaque membre conserve son identité pour ses contributions. Aucun dépôt distant créé.
