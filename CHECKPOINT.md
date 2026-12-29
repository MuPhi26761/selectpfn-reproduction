# SelectPFN · état des calculs vérifiés

**Une seule trajectoire, celle de `main-0` avec la graine 0, suit le calendrier principal de 80 000 mises à jour et la cible de 350 000 cellules par lot.** Elle a repris sur L4 à l’étape 53 331. Les entraînements adaptés et les évaluations sur le Mac ne consomment aucune unité Colab.

Le [guide des expériences](EXPERIENCES.md) relie les 20 tableaux aux différentes variantes. Le [périmètre du modèle standard](output/verification/standard_scope.csv) recense 230 indicateurs sur 16 tableaux. Les références disponibles permettent d’en étudier 205 dès que tous les tests correspondants sont terminés. Dans l’archive actuelle, **205 indicateurs** ont des résultats complets à l’échelle de référence, dont **34 concordent à la précision publiée**, incertitude comprise.

## État vérifié

La [relecture CPU](output/verification/tested_replay_notebook.json) de l’[archive de mesures](output/verification/record_manifest.json) `ca1a8ae7cd7f` a reconstruit 7 rapports et 42 figures à partir de 750 fichiers vérifiés. Les sauvegardes des poids et les relevés du budget ont leur propre date. Les compteurs en direct peuvent avoir progressé.

| Série | Enregistré | Couverture et reste à faire |
|---|---:|---|
| Modèle principal, lots de 350 000 cellules | 80 000 / 80 000 | Entraînement terminé, poids et optimiseur vérifiés |
| Tests du standard à 80 000 étapes intégrés à cette archive | 9 / 9 | 50 990 cas inclus sur 50 990, premiers groupes compris |
| Tableau 6, variantes à 40 000 étapes et 16 000 cellules | 7 / 9 | 9 commencées, 348 630 mises à jour vérifiées, 2 évaluées sur 3 000 cas chacune |
| Modèles adaptés | 17 / 17 | Tous les entraînements réduits sont terminés |
| Mises à jour adaptées | 52 000 / 52 000 | 0 restantes |
| Évaluations adaptées | 44 / 44 | 28 936 cas mesurés sur 28 936 |
| Comparaisons du protocole adapté | 42 / 42 | 18 906 cas mesurés sur 18 906 |
| Évaluations adaptées à l’effectif de test de l’article | 42 / 44 | 209 840 cas en comptant chaque modèle séparément |
| Processus gaussien, lots de 16 000 cellules | 93 584 / 100 000 | Dernier jalon publié dans les évaluations à 25 000 et à 100 000 étapes |

Un modèle adapté terminé a atteint le nombre d’étapes prévu pour son calendrier réduit. Son évaluation sur des données de test et la comparaison avec l’article sont comptées séparément. Les tests étendus incluent leurs premiers cas. Les lignes du tableau ne s’additionnent pas. Le [bilan](output/BILAN.md) détaille les calendriers et les résultats.

Le [dernier export vérifié](output/verification/colab-main-0-paper-80000.json) contient les poids et l’état de l’optimiseur après 10 320 375 tâches et 27 999 116 703 cellules. Le [contrôle de continuité](output/verification/segments/main-78870-80000.json) couvre les 1 130 nouvelles mises à jour sur L4, soit 111 500 tâches en 1 119 secondes. Les [mesures de débit](output/verification/a100/production.csv) et les [essais d’optimisation](output/verification/a100/index.html) séparent entraînement et tests de vitesse.

Au relevé du 29/12/2026 à 07 h 05 UTC, les connexions chronométrées représentaient 99,14 unités. En tenant aussi compte de la variation du solde, le [suivi du budget](output/verification/a100/allowance.json) retient 99,77 unités sur les 150 autorisées. Après réserve de 8 unités, **42,23 unités** restaient disponibles. Aucune session Colab n’était active au dernier relevé.

## Résultats déjà disponibles

- Le [décompte des 50 990 évaluations](output/verification/standard_overlap.csv) regroupe 19 490 jeux distincts et 10 000 tâches de calibration avec leurs propres identifiants. Les prédictions utilisent 12 950 tests distincts. Les tableaux 9 et 19 en partagent 4 320.
- Aux [tableaux 8 et 17](output/verification/panels/final_calibration_strata.csv), les 10 groupes observables sur 10 sont dans la tolérance de 0,05, comme dans l’article. ECE de 0,000673 contre 0,0005, AUPRC de 0,6869 contre 0,691. On a tiré 1 083 752 probabilités sur 10 000 simulations, contre 1 060 307 dans la [figure 4](output/verification/panels/final_reliability.csv).
- [Tableau 13](output/verification/openml-80000/README.md) · Rapport de RMSE par rapport à TabPFN avec la réponse réelle à 80 000 étapes, **1,2270** sur 350 jeux. La valeur publiée est de 1,325.
- [Tableau 12](output/verification/openml-80000/README.md) · AUPRC sur les variables OpenML avec réponse simulée à 80 000 étapes, **0,5658** sur 1 400 jeux. La valeur publiée est de 0,517.
- [Tableau 6](output/verification/sweep-80000/README.md) · AUPRC sur les interactions pures à 80 000 étapes, **0,9202** sur 3 000 jeux. La valeur publiée est de 0,905.
- [Tableau 3](output/verification/low-80000/README.md) · AUPRC à 20 variables à 80 000 étapes, **0,9329** sur 2 400 jeux. La valeur publiée est de 0,916.
- À **80 000 étapes**, l’AUPRC du [modèle standard](output/report/index.html) sur les 7 200 jeux de test vaut **0,7975**. La valeur de l’article, à la précision publiée, est 0,754.
- Au [tableau 7](output/gp-compact/index.html), le réseau à 25 000 étapes avec lots réduits a une erreur absolue moyenne de 0,1502 et retrouve la sélection de référence dans 1 177 cas sur 2 000, soit **58,85 %** contre **78,00 %** dans l’article à la même étape.
- Le [rapport du tableau 6](output/omega-compact/index.html) compare 2 variantes à 40 000 étapes sur les mêmes 3 000 cas que les modèles à 2 000 étapes.
- Au [tableau 9](output/verification/panels/table9_estimates.csv), le modèle terminé à 80 000 étapes donne un rapport de RMSE de **0,9509** par rapport à TabPFN avec huit composantes. La comparaison porte sur 15 répétitions dans chacune des 144 configurations. L’article indique 0,946 sur 50 répétitions.
- Au [tableau 20](output/verification/low-80000/table20.csv), l’écart d’AUPRC avec LinearPFN s’arrondit à +0,050 dans les deux études. La borne inférieure de l’intervalle à 95 % diffère de 0,001.
- Sur les 72 simulations du scénario D des deux premières répétitions, l’AUPRC du standard atteint 0,8071 avec notre générateur initial et 0,7017 en moyenne sur [64 autres tirages](output/verification/panels/design_D_paired.csv). Les poids du générateur de l’auteur ne sont pas connus. Le tableau 1 conserve les 7 200 simulations initiales.
- Sur les [7 200 simulations du tableau 9](output/report/comparison.csv), la sélection au seuil de 50 % donne un rapport de RMSE de 1,0887 par rapport au même réseau recevant les variables actives, contre 1,087 dans l’article. Le score CRPS vaut 1,2386 contre 1,228. Ces deux calculs sont indépendants de TabPFN.
- Sur les [9 720 cas des tableaux 4 et 18](output/verification/panels/standard_support.csv), le standard à 80 000 étapes retrouve toutes les variables utiles sans erreur dans 4 177 cas, contre 658 à 4 000 étapes. Sur les 540 jeux C à 800 lignes, il obtient 167 sélections exactes, soit 0,3093 contre 0,244 au tableau 11.
- Dans le [contrôle du scénario D](output/verification/panels/design_D_recovery.csv), le choix du générateur de réponse déplace le taux de sélection exacte. Sur les mêmes 36 jeux à 300 lignes, le tirage initial donne 11 succès, soit 0,3056, contre une moyenne de 0,0551 pour 64 autres tirages. Le résultat principal conserve le tirage initial et ses 540 jeux.
- Le même contrôle couvre 36 jeux à 800 lignes. Le tirage initial y donne 24 succès, soit 0,6667, contre une moyenne de 0,2639 pour les 64 autres tirages.
- Sur les mêmes 9 720 jeux du [tableau 19](output/verification/panels/support_prediction_training.csv), le rapport des erreurs de prédiction à 80 000 et 4 000 étapes vaut 0,7770. Quand chaque réseau reçoit les vraies variables actives, il vaut 0,8016.
- Les [comparaisons avec l’article](output/compare/index.html) distinguent les résultats à l’échelle d’origine et ceux du protocole adapté. Les trois modèles standard adaptés ont une AUPRC moyenne de 0,6192 sur les 7 200 cas du test de sélection de variables.
- Les quatre jalons à 7 698, 21 543, 36 662 et 48 067 étapes ont chacun leurs neuf évaluations sur 4 998 cas. Sur 720 cas communs, l’AUPRC passe successivement par 0,7120, 0,7333, 0,7754 et 0,7809. Sur les mêmes 7 200 cas, elle atteint respectivement 0,7149, 0,7394, 0,7805 et 0,7845.
- Le [diagnostic complémentaire](output/verification/interim-51039/paired.csv) sur 7 200 cas donne une AUPRC de 0,787086 à 51 039, contre 0,784454 à 48 067. Ce diagnostic laisse inchangés les cinq jalons de la courbe. Les tests du modèle arrivé à 80 000 étapes ont leur propre décompte.
- Le test TabPFN par permutation couvre 144 cas avec une seule composante. L’article en utilise huit sur 1 440 cas. Le [contrôle à huit composantes](output/verification/panels/permutation_ensemble.csv) reprend 48 de ces jeux à 50 variables. La comparaison de prédiction utilise séparément les mêmes jeux d’entraînement et de test pour chaque paire de modèles.
- Au [tableau 19](output/verification/panels/support_prediction_pairs.csv), les moindres carrés connaissent les variables utiles. Les 9 720 erreurs de référence ont été recalculées à l’identique. Le rapport des erreurs de prédiction du standard sur cette référence vaut 1,1491 après 4 000 étapes sur 9 720 cas et 0,8928 après 80 000 étapes sur 9 720 cas.

Les expériences indépendantes donnent des résultats différents de ceux de l’article. Les données publiques ne précisent pas intégralement le hachage des simulations et les poids fixes du scénario D. Le rendu des 59 pages a été vérifié séparément.

## Étapes en cours et à venir

1. Conserver les archives de l’étape 80 000 et le journal complet pour vérifier la continuité de la trajectoire. Les neuf évaluations du modèle standard couvrent les effectifs de test de l’article. La branche issue de l’étape 48 067 et entraînée avec des petits lots reste séparée.
2. Les neuf variantes de pondération ont chacune atteint 2 000 étapes et 3 000 cas. Le modèle knockoff a atteint 3 000 étapes et passé les 20 contrôles d’échange ainsi que le test initial sur 960 cas. Les neuf évaluations initiales du grand réseau sont vérifiées.
3. Vérifier les extensions de récupération exacte et de contrôle des fausses découvertes. La comparaison la plus étendue avec TabPFN couvre 2 160 cas sur 7 200. Vérifier les nouvelles répétitions en conservant les cas initiaux à l’identique.
4. Comparer les poids aux jalons de 25 000 et de 100 000 étapes sur les mêmes 2 000 tâches.
5. Pour le [tableau 6](EXPERIENCES.md#tableau-6--effet-de-la-fréquence-des-interactions), les [dernières sauvegardes vérifiées](output/verification/verified_models.csv) donnent le nombre d’étapes atteint pour chaque poids du mélange. Graine 0, 0 % à 40 000 étapes, 1 % à 40 000 étapes, 3 % à 29 538 étapes, 12 % à 39 092 étapes et 30 % à 40 000 étapes. Graine 1, 1 % à 40 000 étapes, 3 % à 40 000 étapes, 12 % à 40 000 étapes et 30 % à 40 000 étapes. Les résultats sur les 3 000 jeux de test sont publiés après les 40 000 étapes et la vérification des prédictions.

La [relecture CPU](README.md) utilise le carnet et les mesures de la même version. Les poids récents, l’état d’AdamW, le carnet de session et les relevés détaillés du compte sont conservés dans la sauvegarde privée locale.
