# SelectPFN · état des calculs vérifiés

**Une seule trajectoire, celle de `main-0` avec la graine 0, suit le calendrier principal de 80 000 mises à jour et la cible de 350 000 cellules par lot.** Elle a repris sur L4 à l’étape 53 331. Les entraînements adaptés et les évaluations sur le Mac ne consomment aucune unité Colab.

Le [guide des expériences](EXPERIENCES.md) relie les 20 tableaux aux différentes variantes. Le [périmètre du modèle standard](output/verification/standard_scope.csv) recense 230 indicateurs sur 16 tableaux. Les références disponibles permettent d’en étudier 205 dès que tous les tests correspondants sont terminés. Dans l’archive actuelle, **0 indicateurs** ont des résultats complets à l’échelle de référence, dont **0 concordent à la précision publiée**, incertitude comprise.

## État vérifié

La [relecture CPU](output/verification/tested_replay_notebook.json) de l’[archive de mesures](output/verification/record_manifest.json) `7c651fe3bb6c` a reconstruit 6 rapports et 36 figures à partir de 588 fichiers vérifiés. Les sauvegardes des poids et les relevés du budget ont leur propre date. Les compteurs en direct peuvent avoir progressé.

| Série | Enregistré | Couverture et reste à faire |
|---|---:|---|
| Modèle principal, lots de 350 000 cellules | 67 912 / 80 000 | 12 088 étapes avant les évaluations finales |
| Tests du standard à 80 000 étapes aux effectifs de l’article | 0 / 9 | 0 cas enregistrés sur 50 990, premiers groupes compris |
| Tableau 6, variantes à 40 000 étapes et 16 000 cellules | 0 / 9 | 0 variantes évaluées sur 3 000 cas chacune |
| Modèles adaptés | 16 / 17 | Entraînement du grand réseau en cours |
| Mises à jour adaptées | 50 500 / 52 000 | 1 500 restantes |
| Évaluations adaptées | 35 / 44 | 23 938 cas mesurés sur 28 936 |
| Méthodes de comparaison du panel adapté | 42 / 42 | 18 906 cas mesurés sur 18 906 |
| Évaluations adaptées à l’effectif de test de l’article | 29 / 44 | 120 090 cas en comptant chaque modèle séparément |
| Processus gaussien, lots de 16 000 cellules | 25 000 / 100 000 | Évaluations à 25 000 et à 100 000 |

Un modèle adapté terminé a atteint le nombre d’étapes prévu pour son calendrier réduit. Son évaluation sur des données de test et la comparaison avec l’article sont comptées séparément. Les tests étendus incluent leurs premiers cas. Les lignes du tableau ne s’additionnent pas. Le [bilan](output/BILAN.md) détaille les calendriers et les résultats.

Le [dernier export vérifié](output/verification/colab-main-0-paper-67912.json) contient les poids et l’état de l’optimiseur après 9 176 384 tâches et 23 768 863 859 cellules. Le [contrôle de continuité](output/verification/segments/main-64234-67912.json) couvre les 3 678 nouvelles mises à jour sur L4, soit 350 852 tâches en 3 601 secondes. Les [mesures de débit](output/verification/a100/production.csv) et les [essais d’optimisation](output/verification/a100/index.html) séparent entraînement et tests de vitesse.

Au relevé du 28/12/2026 à 12 h 57 UTC, le [budget cumulé](output/verification/a100/allowance.json) était estimé à 76,47 unités sur les 150 autorisées. Après réserve de 8 unités, **65,53 unités** restaient disponibles. Une session était active au dernier relevé.

## Résultats déjà disponibles

- Au [tableau 7](output/gp-compact/index.html), le réseau à 25 000 étapes avec lots réduits a une erreur absolue moyenne de 0,1502 et retrouve exactement la sélection de référence dans 58,85 % des 2 000 cas.
- Au [tableau 9](output/verification/prediction-144/table9_estimates.csv), le jalon intermédiaire à 48 067 étapes donne un rapport de RMSE de **0,9590** par rapport à TabPFN avec huit composantes. La comparaison porte sur 1 répétition dans chacune des 144 configurations. L’article indique 0,946 sur 50 répétitions.
- Les [comparaisons avec l’article](output/compare/index.html) distinguent les résultats à l’échelle d’origine et ceux du protocole adapté. Les trois modèles standard adaptés ont une AUPRC moyenne de 0,6192 sur les 7 200 cas du test de sélection de variables.
- Les quatre jalons à 7 698, 21 543, 36 662 et 48 067 étapes ont chacun leurs neuf évaluations sur 4 998 cas. Sur 720 cas communs, l’AUPRC passe successivement par 0,7120, 0,7333, 0,7754 et 0,7809. Sur les mêmes 7 200 cas, elle atteint respectivement 0,7149, 0,7394, 0,7805 et 0,7845.
- Le [diagnostic complémentaire](output/verification/interim-51039/paired.csv) sur 7 200 cas donne une AUPRC de 0,787086 à 51 039, contre 0,784454 à 48 067. Ce diagnostic laisse inchangés les cinq jalons de la courbe. L’étape 67 912 correspond à la sauvegarde de l’entraînement. Les évaluations finales attendent l’étape 80 000.
- Le test TabPFN par permutation couvre 144 cas avec une seule composante. L’article en utilise huit sur 1 440 cas. La comparaison de prédiction avec huit composantes utilise séparément les mêmes jeux d’entraînement et de test pour chaque paire de modèles.
- Les [mesures de prédiction du tableau 19](output/verification/panels/support_prediction_pairs.csv) utilisent la même référence de moindres carrés pour chaque paire. Les 9 720 erreurs de référence ont été recalculées à l’identique. Sur les 324 premiers cas, le rapport des erreurs vaut 1,1490 pour le modèle standard adapté et 0,8994 au jalon de 48 067 étapes.

Les expériences indépendantes donnent des résultats différents de ceux de l’article. Les données publiques ne précisent pas intégralement le hachage des simulations et les poids fixes du scénario D. Le rendu des 59 pages a été vérifié séparément.

## Étapes en cours et à venir

1. Vérifier chaque export de la session sur L4. La commande `python -m scripts.l4_fit notebook 67912` crée un carnet inactif pour le dernier jalon vérifié. Compléter les neuf évaluations du modèle standard en commençant par les 7 200 cas du tableau 1. La branche issue de l’étape 48 067 et entraînée avec des petits lots reste séparée.
2. Les neuf variantes de pondération ont chacune atteint 2 000 étapes et 3 000 cas. Le modèle knockoff a atteint 3 000 étapes et passé les 20 contrôles d’échange ainsi que le test initial sur 960 cas. Vérifier séparément les neuf évaluations du grand réseau.
3. Vérifier les extensions de récupération exacte et de contrôle des fausses découvertes. La comparaison la plus étendue avec TabPFN couvre 144 cas sur 7 200. Vérifier les nouvelles répétitions en conservant les cas initiaux à l’identique.
4. Comparer les poids aux jalons de 25 000 et de 100 000 étapes sur les mêmes 2 000 tâches.
5. Le [protocole du tableau 6](EXPERIENCES.md#tableau-6--effet-de-la-fréquence-des-interactions) commence par les poids 0 % et 30 % à graine fixée. Les rapports distinguent les entraînements à lots réduits et le modèle standard.

La [relecture CPU](README.md) utilise le carnet et les mesures de la même version. Les poids récents, l’état d’AdamW, le carnet de session et les relevés détaillés du compte sont conservés dans la sauvegarde privée locale.
