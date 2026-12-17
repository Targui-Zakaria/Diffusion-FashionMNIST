# Version 2 — suivi
Étape 1 en cours. Python 3.12.10 et Git 2.56.0, RTX 5060 Laptop 8151 Mio. Dépôt local neuf, archives copiées. Installation de CUDA en cours. Étapes 2 à 14 à vérifier.

01_data_exploration.ipynb exécuté et validé.

02_data_preprocessing.ipynb exécuté et validé.

03_forward_diffusion.ipynb exécuté et validé.

04_unet_architecture.ipynb exécuté et validé.
Étape 1 validée. Environnement .venv PyTorch 2.7.1 cu128, noyau fashion-v2, pip check OK et tenseur CUDA vérifié.
Étapes 2 à 5 validées par les carnets 01 à 04. Données 20000 / 2500 / 5000, pas 0 à 999 et sortie 2 × 1 × 28 × 28.
Étape 6 en cours. Test GPU de deux lots puis reprise réussie avant entraînement complet autorisé sur RTX 5060.
Étape 6 terminée sur CUDA, 20 époques, MSE finale 0,03793 et validation 0,04050.

01_data_exploration.ipynb exécuté et validé.

02_data_preprocessing.ipynb exécuté et validé.

03_forward_diffusion.ipynb exécuté et validé.

04_unet_architecture.ipynb exécuté et validé.

05_ddpm_training.ipynb exécuté et validé.

06_ddpm_generation.ipynb exécuté et validé.

07_ddim_generation.ipynb exécuté et validé.

09_models_comparison.ipynb exécuté et validé.
Étapes 7 à 10. Neuf grilles, trois répétitions après préchauffage, 27 mesures dans timings.csv. Évaluation en cours.
Étape 13. Windows a bloqué la DLL de scikit-learn 1.10. Version 1.6.1 testée et épinglée. 16 tests réussis.
