# SelectPFN · reprise du 28 décembre 2026

**Une seule trajectoire, celle de `main-0` avec la graine 0, suit le calendrier principal de 80 000 mises à jour et la cible de 350 000 cellules par lot.** Elle a repris sur L4 à l’étape 53 331. En parallèle, le Mac exécute des entraînements et des évaluations sur des versions adaptées. Il ne consomme aucune unité Colab.

Le [guide des expériences](EXPERIENCES.md) relie les 20 tableaux aux différentes variantes. Le [périmètre du modèle standard](output/verification/standard_scope.csv) recense 230 indicateurs sur 16 tableaux. 205 pourront être étudiés avec les références déjà disponibles si les neuf évaluations finales sont complètes. Aucune valeur intermédiaire ne remplace un résultat final.

## État vérifié

La [relecture CPU](output/verification/tested_replay_notebook.json) de l’[archive de mesures](output/verification/record_manifest.json) `ed7c1db22564` a reconstruit 5 rapports et 30 figures à partir de 581 fichiers vérifiés. Les sauvegardes des poids et les relevés du budget ont leur propre date. Les compteurs en direct peuvent avoir progressé.

| Série | Enregistré | Couverture et reste à faire |
|---|---:|---|
| Modèle principal, lots de 350 000 cellules | 64 234 / 80 000 | 15 766 étapes avant les neuf évaluations finales |
| Modèles adaptés | 16 / 17 | Entraînement du grand réseau en cours |
| Mises à jour adaptées | 48 700 / 52 000 | 3 300 restantes |
| Évaluations adaptées | 35 / 44 | 23 938 cas mesurés sur 28 936 |
| Méthodes de comparaison du panel adapté | 42 / 42 | 18 906 cas mesurés sur 18 906 |
| Évaluations adaptées à l’effectif de test de l’article | 29 / 44 | 120 090 cas en comptant chaque modèle séparément |
| Processus gaussien, lots de 16 000 cellules | 9 927 / 100 000 | Évaluations à 25 000 et à 100 000 |

Un modèle adapté terminé a atteint le nombre d’étapes prévu pour son calendrier réduit. Son évaluation sur des données de test et la comparaison avec l’article sont comptées séparément. Les tests étendus incluent leurs premiers cas. Les lignes du tableau ne s’additionnent pas. Le [bilan](output/BILAN.md) détaille les calendriers et les résultats.

Le [dernier export vérifié](output/verification/colab-main-0-paper-64234.json) contient les poids et l’état de l’optimiseur après 8 825 532 tâches et 22 482 041 806 cellules. Le [contrôle de continuité](output/verification/segments/main-60583-64234.json) couvre les 3 651 nouvelles mises à jour sur L4, soit 346 701 tâches en 3 600 secondes. Les [mesures de débit](output/verification/a100/production.csv) et les [essais d’optimisation](output/verification/a100/index.html) séparent entraînement et tests de vitesse.

Au relevé du 28/12/2026 à 11 h 58 UTC, le [budget cumulé](output/verification/a100/allowance.json) était estimé à 73,82 unités sur les 150 autorisées. Après réserve de 8 unités, **68,18 unités** restaient disponibles. La seizième session utilise une L4 à 2,73 unités par heure.

## Résultats déjà disponibles

- Les [comparaisons avec l’article](output/compare/index.html) distinguent les résultats à l’échelle d’origine et ceux du protocole adapté. Les trois modèles standard adaptés ont une AUPRC moyenne de 0,6192 sur les 7 200 cas du test de sélection de variables.
- Les quatre jalons à 7 698, 21 543, 36 662 et 48 067 étapes ont chacun leurs neuf évaluations sur 4 998 cas. Sur 720 cas communs, l’AUPRC passe successivement par 0,7120, 0,7333, 0,7754 et 0,7809. Sur les mêmes 7 200 cas, elle atteint respectivement 0,7149, 0,7394, 0,7805 et 0,7845.
- Le [diagnostic complémentaire](output/verification/interim-51039/paired.csv) sur 7 200 cas donne une AUPRC de 0,787086 à 51 039, contre 0,784454 à 48 067. Ce diagnostic laisse inchangés les cinq jalons de la courbe. L’étape 64 234 correspond à la sauvegarde de l’entraînement. Elle n’a pas été évaluée.
- Le test TabPFN par permutation couvre 144 cas avec une seule composante. L’article en utilise huit sur 1 440 cas. La comparaison de prédiction avec huit composantes utilise séparément les mêmes jeux d’entraînement et de test pour chaque paire de modèles.
- Les [mesures de prédiction du tableau 19](output/verification/panels/support_prediction_pairs.csv) utilisent la même référence de moindres carrés pour chaque paire. Les 9 720 erreurs de référence ont été recalculées à l’identique. Sur les 324 premiers cas, le rapport des erreurs vaut 1,1490 pour le modèle standard adapté et 0,8994 au jalon de 48 067 étapes.

Les expériences indépendantes donnent des résultats différents de ceux de l’article. Les données publiques ne précisent pas intégralement le hachage des simulations et les poids fixes du scénario D. Le rendu des 59 pages a été vérifié séparément.

## Étapes en cours et à venir

1. Vérifier chaque export de la session sur L4. La commande `python -m scripts.l4_fit notebook 64234` génère un carnet inactif pour le dernier jalon vérifié. Chaque bloc dure au plus 60 minutes, avec contrôle du budget, du journal et des poids entre les blocs. La variante à petits lots à 48 811 reste séparée.
2. Les neuf variantes de pondération ont chacune atteint 2 000 étapes et 3 000 cas. Le modèle knockoff a atteint 3 000 étapes et passé les 20 contrôles d’échange ainsi que le test initial sur 960 cas. Vérifier séparément les neuf évaluations du grand réseau.
3. Vérifier les extensions de récupération exacte et de contrôle des fausses découvertes. Compléter les comparaisons de prédiction avec TabPFN sur 720 cas à cinq répétitions. Chaque extension doit conserver ses cas initiaux à l’identique.
4. Conserver chaque sauvegarde vérifiée avec son empreinte et la liste des segments précédents. Comparer les deux jalons sur les 2 000 mêmes tâches et vérifier l’état de l’optimiseur à la reprise.
5. Au terme des 80 000 mises à jour, faire les neuf évaluations et compléter d’abord les 7 200 cas du tableau 1. Utiliser `scripts.final_panel` pour vérifier les observations, puis figer la version finale.

La [relecture CPU](README.md) utilise le carnet et les mesures de la même version. Les poids récents, l’état d’AdamW, le carnet de session et les relevés détaillés du compte sont conservés dans la sauvegarde privée locale.
