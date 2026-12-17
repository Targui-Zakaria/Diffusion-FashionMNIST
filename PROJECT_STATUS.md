# Suivi de la version 2 — 17 décembre 2026

Pourcentages de réalisation des livrables locaux. T = terminée et contrôlée localement, P = partiellement validée. Le projet antérieur est séparé. Aucun rapport, support oral ou diaporama ajouté dans cette version.

| Étape | État | Fichiers et contrôles réellement exécutés | Incident ou suite |
|---|---|---|---|
| 1 Environnement | T 100 % | .venv, configs/config.yaml, Python 3.12.10, pip check, torch 2.7.1 cu128, calcul RTX 5060 8151 Mio, noyau fashion-v2 | scikit-learn 1.10 bloqué par Windows, corrigé avec 1.6.1 |
| 2 Exploration | T 100 % | notebook 01, src/dataset.py, distribution.png, examples.png. 60 000 et 10 000, MD5 vérifiés | Archives locales réutilisées |
| 3 Prétraitement | T 100 % | 02, preprocessing.py, indices disjoints, 4 000 + 500 + 1 000 par classe | Aucun échec |
| 4 Diffusion directe | T 100 % | 03, diffusion.py, forward_diffusion.png, 7 niveaux et inversion au dernier pas testée | Aucun échec |
| 5 Architecture | T 100 % | 04, unet.py, 605 057 paramètres, formes et gradients finis | Aucun échec |
| 6 Entraînement | T 100 % | 05, train.py, test CPU puis GPU et reprise courte, 20 époques GPU en 74,03 s cumulées, pic PyTorch 209,88 Mio, meilleur epoch 20, MSE train 0,03793 et val 0,04050 | best_model.pth et last_model.pth privés, training_history.csv et training_loss.png suivis |
| 7 DDPM | T 100 % | 06, ddpm.py, sampling.py, 1 000 pas, 2,803 s par lot | Quelques textures bruitées |
| 8 DDIM | T 100 % | 07, ddim.py, 100/50/25/10 pas, gains de 10,26 à 107,17 | Effet non monotone sur la qualité |
| 9 CFG | T 100 % | 08, cfg.py, 5 guidages à 50 pas, 25 images par grille | Dégradation à guidage élevé, 29,6 % à 3 |
| 10 Comparaison | T 100 % | 09, benchmark.py, timings.csv, speed.csv, performance.png. 27 mesures et 9 préchauffages avec synchronisation | Trois répétitions seulement |
| 11 Évaluation | T 100 % | 10, classifier.py, evaluate.py, real.csv, 10 matrices de confusion, final.csv. CNN 96,66 % sur 5 000 réelles, 4 500 synthétiques. DDIM 25 guidage 1 premier | FID64 propre au CNN, un entraînement |
| 12 Gradio | T 100 % | demo/app.py, README, appel HTTP réel sur CUDA pour 5 sacs et test du verrou DDPM | Interface locale, vérifier le cadrage avant capture |
| 13 Tests | T 100 % | tests/test_pipeline.py, 16 réussis, 10 carnets validés et exécutés avec graphiques | Colab et Kaggle documentés, non exécutés |
| 14 Dépôt | P 90 % | .gitignore, docs, README, LICENSE, Git local et commits, tickets proposés | Licence publique à choisir collectivement, aucun envoi ni ticket distant |

Les CSV sont sous results/metrics et results/comparisons. Les graphiques sont sous results/figures et les grilles sous results/generated_images. Les essais CUDA locaux sont la référence. Le premier test court CPU a précédé le test GPU et la reprise de deux lots. Les résultats de test court conservés correspondent à la reprise GPU.

## Journal des exécutions suivantes
Le lanceur ajoute une entrée après validation de chaque carnet.
