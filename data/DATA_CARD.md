# Fashion-MNIST
Source [Zalando Research, Xiao, Rasul et Vollgraf](https://github.com/zalandoresearch/fashion-mnist). Archives IDX compressées du dépôt ou du miroir TensorFlow. Les quatre MD5 sont contrôlés à chaque lecture. La copie locale initiale a été réutilisée après vérification. Les fichiers bruts sont ignorés par Git.

Les 60 000 images du train et les 10 000 du test sont des niveaux de gris de 28 × 28 pixels. Sur les classes 0 T-shirt, 1 pantalon, 3 robe, 7 basket et 8 sac, une permutation Torch de graine 42 par classe avec un générateur commun sépare 4 000 images pour apprendre et 500 pour valider. Les 1 500 restantes de chaque classe du train sont exclues. Le test officiel filtré contient 1 000 exemples par classe. Les indices de train et validation sont disjoints.

Normalisation par x/127,5 − 1, sans augmentation. Le CNN et le générateur utilisent le même apprentissage réel. Le CNN est évalué sur les 5 000 images de test. Pour les distances, 500 par classe servent de référence et les 500 autres de témoin réel. Les comparaisons sont exploratoires, le test contribue au classement des méthodes. Aucun transfert à des photos couleur ou à d’autres catégories n’est établi.
