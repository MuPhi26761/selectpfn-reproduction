# SelectPFN · Bilan de la reproduction

Cette version correspond à l’archive de mesures `ca1a8ae7cd7fdd63…`. Les chiffres ci-dessous concernent les résultats sauvegardés et vérifiés. Un calcul encore en cours peut être plus avancé.

**Le rendu des 59 pages a été reproduit. Les résultats expérimentaux diffèrent encore.** Le [contrôle du PDF](../reference/render_audit.json) compare le texte et les pixels à 144 ppp. Le recalcul indépendant des tableaux et figures à partir des données sauvegardées a reproduit les fichiers numériques de cette version à l’octet près.

[Comparer les résultats](compare/index.html) · [Tableaux et figures en PDF](pdf/SelectPFN-comparison.pdf) · [Tableau de bord](budget/index.html) · [Rapport de recherche](pdf/SelectPFN-independent.pdf)

## Résultats du modèle entraîné sur Colab

Le standard de graine 0 a terminé les **80 000 mises à jour**. Cette archive contient **50 990 évaluations sur 50 990** et **9 séries complètes sur 9**. Plusieurs tableaux réutilisent les mêmes jeux. Les petits entraînements sur le Mac sont présentés séparément plus bas.

| Tableau | Mesure | Cas inclus / prévus | Modèle final | Article | Test |
|---:|---|---:|---:|---:|---|
| 1 | Classement des variables utiles · AUPRC | 7 200 / 7 200 | 0,7975 | 0,754 | Complet |
| 1 | Sélection entièrement correcte | 7 200 / 7 200 | 0,2447 | 0,192 | Complet |
| 1 | Part de fausses découvertes | 7 200 / 7 200 | 0,0725 | 0,070 | Complet |
| 3 | Classement parmi 20 variables · AUPRC | 2 400 / 2 400 | 0,9329 | 0,916 | Complet |
| 6 | Seuil de détection à 50 % pour la deuxième interaction | 3 000 / 3 000 | 197,6 | 249 | Complet |
| 8 | Erreur de calibration moyenne | 10 000 / 10 000 | 0,00067 | 0,0005 | Complet |
| 11 | Sélection exacte dans le scénario C à 800 lignes | 540 / 540 | 0,3093 | 0,244 | Complet |
| 12 | OpenML avec réponse simulée · AUPRC | 1 400 / 1 400 | 0,5658 | 0,517 | Complet |
| 13 | OpenML avec réponse observée · RMSE / TabPFN | 350 / 350 | 1,2270 | 1,325 | Complet |
| 19 | RMSE / bruit dans le scénario C à 800 lignes | 540 / 540 | 1,1721 | 1,219 | Complet |
| 9 | Simulations · RMSE / TabPFN | 2 160 / 7 200 | 0,9509 | 0,946 | Partiel |

Une AUPRC élevée indique un meilleur classement. Pour le rapport des erreurs de prédiction RMSE / TabPFN, un résultat inférieur à 1 donne l’avantage à SelectPFN. Les colonnes « Cas inclus / prévus » et « Test » concernent chaque mesure, y compris le nombre de comparaisons possibles avec TabPFN.

Sur les **205 indicateurs** du standard calculés avec les effectifs requis, **34** concordent à la précision publiée, bornes d’intervalle comprises. Parmi ces concordances, **13** portent sur des valeurs p. Le [décompte par indicateur](verification/standard_scope.csv) conserve les répétitions d’un tableau à l’autre. Une égalité après arrondi ne prouve pas l’identité des données.

## Entraînement principal et entraînements adaptés

À chaque étape, le réseau analyse un lot de tableaux simulés. Il apprend à reconnaître les variables utiles et à prédire la réponse sur de nouvelles lignes, puis ajuste ses poids une fois. Le nombre de cellules d’un tableau est le produit du nombre de lignes par le nombre de variables. Le nombre de tableaux par lot varie selon leur taille.

Les deux entraînements ci-dessous ont la même architecture et la même graine aléatoire. Chacun possède ses propres poids et son propre compteur. Leurs étapes ne s’additionnent pas.

| Entraînement de `main-0` | Étapes vérifiées | Étapes prévues | Cellules visées par lot | Tableaux vus |
|---|---:|---:|---:|---:|
| Principal | 80 000 | 80 000 | 350 000 | 10 320 375 |
| Adapté | 4 000 | 4 000 | 16 000 | 24 332 |

Sur l’ensemble du [plan d’entraînement](budget/training.csv), le modèle standard adapté traite environ 0,39 % des cellules du modèle principal. Le temps de calcul dépend également des dimensions de chaque tableau.

Un entraînement est terminé lorsque les poids ont été vérifiés à la dernière étape prévue. Une évaluation est terminée lorsque tous ses cas ont été mesurés. Un modèle peut avoir plusieurs évaluations. La concordance des résultats avec l’article se mesure séparément.


## Quelle partie des tableaux dépend du modèle standard de graine 0 ?

Les 9 séries de tests de ce modèle totalisent 50 990 évaluations en comptant séparément la sélection et la prédiction sur des jeux communs. Le [détail par indicateur](verification/standard_scope.csv) recense **230 indicateurs répartis sur 16 tableaux** où le modèle standard est le sujet principal. Les 848 indicateurs de l’article incluent des répétitions entre tableaux. Chaque estimation est regroupée avec son intervalle ou son erreur standard éventuels. Les effectifs et les paramètres du tableau 14 sont exclus.

| Données nécessaires en plus des poids finaux et de leurs tests | Indicateurs |
|---|---:|
| Aucune méthode concurrente | 174 |
| Comparaison dont la méthode de référence a tous ses cas | 31 |
| Comparaison dont la méthode de référence a encore des cas manquants | 8 |
| Correction de Holm sur toute la famille, y compris le grand réseau | 17 |

Les neuf séries du modèle sont terminées. Sur les **205 indicateurs** calculés aux effectifs de référence, **34** concordent à la précision publiée, incertitude comprise. Il reste **25 indicateurs** à compléter. 8 indicateurs dépendent encore de comparaisons avec une méthode de référence sur tous les cas. 17 valeurs corrigées par la méthode de Holm demandent l’ensemble des tests de leur famille, y compris ceux du grand réseau. Les comparaisons incomplètes concernent `tab_all`, `tab_perm`, `tab_shap`. Les essais réduits et les mesures intermédiaires sont exclus de ce décompte.

### Retrouve-t-on les mêmes écarts entre les méthodes ?

Sur les **15 comparaisons d’AUPRC complètes** des tableaux 15 et 20 portant sur le modèle standard, **15** donnent un avantage moyen à SelectPFN dans les deux études. Les intervalles se recoupent dans 4 cas et restent séparés dans 11 cas, en tenant compte de la précision des chiffres publiés. Cette lecture précède la correction de Holm sur la famille complète.

Au total, **33 indicateurs complets du standard** comportent une estimation et deux bornes numériques. Le tableau compte chaque ligne publiée, y compris les résultats repris dans plusieurs tableaux. Les simulations ont été régénérées indépendamment.

| Comparaison des intervalles | Nombre |
|---|---:|
| Recouvrement certain malgré l’arrondi | 10 |
| Intervalles séparés malgré l’arrondi | 22 |
| Conclusion sensible à l’arrondi | 1 |

À la précision publiée, 2 estimations ponctuelles concordent parmi ces 33 indicateurs. Le nombre de concordances incluant aussi les deux bornes est de **0**. Le [détail des intervalles](verification/interval_diagnostics.csv) couvre toutes les méthodes. Le recouvrement reste descriptif et ne constitue pas un test d’équivalence entre les études.

## Avancement du protocole adapté

| Travail | Terminé | Prévu |
|---|---:|---:|
| Entraînements | 17 | 17 |
| Mises à jour des paramètres | 52 000 | 52 000 |
| Évaluations des modèles | 44 | 44 |
| Cas mesurés pour ces modèles | 28 936 | 28 936 |
| Comparaisons avec les autres méthodes | 42 | 42 |
| Cas mesurés pour les comparaisons | 18 906 | 18 906 |

**42 des 44 évaluations** ont aussi atteint l’[effectif de test de l’article](extended/coverage.csv) avec les mêmes poids adaptés. Elles représentent 209 840 observations, dont 28 468 déjà comptées dans les tests initiaux. Un cas testé sur deux modèles donne deux observations. Les extensions ne demandent aucun nouvel entraînement.

Chaque entraînement adapté conserve les dimensions du réseau, les familles de simulations et les tailles maximales de tableaux. Il utilise 5 % des mises à jour avec une cible de 16 000 cellules par lot au lieu de 350 000. Le coût d’une mise à jour dépend des dimensions et du modèle.

### Que comptent les 17 entraînements adaptés ?

Chaque ligne regroupe des modèles avec le même calendrier. Les deux dernières colonnes indiquent les nombres d’étapes prévus par modèle. Pour les lots d’origine, le protocole vise 350 000 cellules, au milieu de la plage de 300 000 à 400 000 de l’article. La variante du mélange reprend la durée standard par hypothèse. Pour knockoff+, le plan retient la borne haute de la plage de 50 000 à 60 000 étapes.

| Famille | Adaptés terminés | Étapes adaptées | Étapes de référence |
|---|---:|---:|---:|
| Standard, graines 0, 1 et 2 | 3 / 3 | 4 000 | 80 000 |
| Grand réseau | 1 / 1 | 6 000 | 120 000 |
| Modification du mélange de simulations | 1 / 1 | 4 000 | 80 000 |
| Fréquence des interactions, tableau 6 | 9 / 9 | 2 000 | 40 000 |
| Variables témoins, knockoff+ | 1 / 1 | 3 000 | 60 000 |
| Processus gaussiens, réseau standard | 1 / 1 | 5 000 | 100 000 |
| Processus gaussiens, grand réseau | 1 / 1 | 4 000 | 80 000 |

Les deux évaluations du processus gaussien standard utilisent les poids enregistrés à deux moments du même entraînement. Le modèle principal avec les lots de 350 000 cellules et la série supplémentaire de 100 000 étapes en petits lots pour les processus gaussiens sont suivis séparément.

## Résultats principaux

L’AUPRC mesure la qualité du classement des variables pertinentes. Une valeur plus élevée est préférable. Chaque colonne ci-dessous utilise les mêmes cas pour les méthodes présentées. Les 720 premiers cas font partie des 7 200.

| Modèle | Étapes | AUPRC sur 720 cas | AUPRC sur 7 200 cas |
|---|---:|---:|---:|
| Adapté · main-0 | 4 000 | 0,6104 | 0,6123 |
| Adapté · main-1 | 4 000 | 0,6200 | 0,6213 |
| Adapté · main-2 | 4 000 | 0,6208 | 0,6239 |
| Adapté · ablation | 4 000 | 0,6117 | 0,6116 |
| Adapté · large | 6 000 | 0,6445 | 0,6452 |
| Lots d’origine | 7 698 | 0,7120 | 0,7149 |
| Lots d’origine | 21 543 | 0,7333 | 0,7394 |
| Lots d’origine | 36 662 | 0,7754 | 0,7805 |
| Lots d’origine | 48 067 | 0,7809 | 0,7845 |
| Lots d’origine | 80 000 | 0,7943 | 0,7975 |

Pour les trois graines d’entraînement, la moyenne des modèles adaptés passe de **0,6171** à **0,6192** en étendant le test. La moyenne publiée au tableau 11 est de **0,750**. L’augmentation du nombre de cas modifie peu la moyenne.

L’entraînement principal sur Colab avec les lots d’origine a été vérifié jusqu’à **80 000 étapes sur 80 000**. Le tableau 1 indique 0,754 pour le modèle final. Le modèle final obtient 0,797462 sur les 7 200 cas.

### Tableau 1 · Modèle final à 80 000 étapes

Sur les 7 200 jeux de test, chaque estimation est suivie de son intervalle à 95 %. L’écart est la mesure moins la valeur publiée. Une valeur plus faible est préférable pour la part de fausses découvertes et plus élevée pour les quatre autres mesures.

| Mesure | Modèle Colab | Article · 80 000 étapes | Écart |
|---|---:|---:|---:|
| Aire sous la courbe précision-rappel | 0,7975 [0,7921 à 0,8028] | 0,754 [0,748 à 0,759] | 0,0435 |
| Aire sous la courbe ROC | 0,9400 [0,9380 à 0,9421] | 0,922 [0,919 à 0,924] | 0,0180 |
| Part des variables utiles retrouvées | 0,6704 [0,6635 à 0,6775] | 0,612 [0,605 à 0,619] | 0,0584 |
| Part de fausses découvertes | 0,0725 [0,0688 à 0,0762] | 0,070 [0,066 à 0,073] | 0,0025 |
| Récupération exacte | 0,2447 [0,2350 à 0,2553] | 0,192 [0,183 à 0,202] | 0,0527 |

Les [intervalles par étape](verification/panels/main_intervals.csv) proviennent de 2 000 rééchantillonnages de jeux entiers à poids fixes. Ils décrivent la variabilité sur les jeux de test. L’incertitude entre entraînements demande plusieurs graines.

### Que changent les 31 933 dernières mises à jour ?

Les deux étapes du même entraînement sont évaluées sur les mêmes 7 200 jeux. Les 720 premiers cas sont inclus dans ces 7 200 jeux. On soustrait la valeur à 48 067 étapes de la valeur finale. Une baisse est favorable pour la part de fausses découvertes. Les quatre autres mesures s’améliorent quand elles augmentent.

| Mesure | 48 067 étapes | 80 000 étapes | Écart apparié et intervalle à 95 % |
|---|---:|---:|---:|
| AUPRC | 0,7845 | 0,7975 | 0,0130 [0,0120 à 0,0140] |
| AUROC | 0,9364 | 0,9400 | 0,0036 [0,0031 à 0,0040] |
| Variables utiles retrouvées | 0,6516 | 0,6704 | 0,0187 [0,0168 à 0,0207] |
| Part de fausses découvertes | 0,0828 | 0,0725 | -0,0103 [-0,0130 à -0,0075] |
| Sélection exacte | 0,2117 | 0,2447 | 0,0331 [0,0268 à 0,0390] |

Les [intervalles appariés](verification/panels/full_main_contrasts.csv) utilisent les mêmes jeux dans les deux colonnes à chaque rééchantillonnage. Ils décrivent les écarts entre ces deux jeux de poids sur les simulations reconstruites. La variabilité entre graines d’entraînement reste à mesurer à cette échelle.

### Quelle part de l’écart d’AUPRC vient du scénario D ?

Chacun des quatre scénarios pèse un quart de la moyenne. La colonne A, B et C regroupe les 5 400 cas des trois premiers scénarios. D comprend 1 800 cas. La contribution de D vaut le quart de son écart à la figure 1 du papier. Les contributions s’additionnent avec leur signe.

| Étapes | A, B et C | D | Ensemble | Écart global | Contribution de D |
|---:|---:|---:|---:|---:|---:|
| Figure 1 ≈ | 0,7790 | 0,6774 | 0,7536 | — | — |
| 7 698 | 0,7055 | 0,7431 | 0,7149 | -0,0387 | 0,0164 |
| 21 543 | 0,7278 | 0,7741 | 0,7394 | -0,0142 | 0,0242 |
| 36 662 | 0,7766 | 0,7924 | 0,7805 | 0,0270 | 0,0287 |
| 48 067 | 0,7799 | 0,7982 | 0,7845 | 0,0309 | 0,0302 |
| 80 000 | 0,7933 | 0,8100 | 0,7975 | 0,0439 | 0,0331 |

La figure donne des lectures approximatives. En tenant compte des arrondis des tableaux, la contribution de D à 80 000 étapes se situe entre 0,0312 et 0,0337. Ces [bornes d’arrondi](verification/panels/main_designs.csv) décrivent la précision du texte publié. Elles ne mesurent pas la variabilité statistique.

Les poids fixes du réseau qui génère les réponses de D sont inconnus. La décomposition localise les écarts sans en établir la cause. Les quatre scénarios restent dans le résultat principal.

### Que change le choix des poids du scénario D ?

Ce diagnostic reprend deux répétitions de chaque configuration de D. Pour chaque réseau qui génère les réponses, les mêmes poids servent sur tous les jeux. Les variables, les indices actifs, le bruit standardisé, le rapport signal sur bruit et le modèle SelectPFN restent fixes à chaque étape. Seul le réseau générateur change.

| Étapes | Étude | Jeux | AUPRC initiale | Moyenne des 64 autres tirages | Tirages au-dessus du premier |
|---:|---|---:|---:|---:|---:|
| 36 662 | Principale | 72 | 0,7946 | 0,6886 | 2 / 64 |
| 36 662 | 20 variables | 24 | 0,9104 | 0,8829 | 12 / 64 |
| 36 662 | Variables réelles | 28 | 0,4997 | 0,4670 | 8 / 64 |
| 80 000 | Principale | 72 | 0,8071 | 0,7017 | 2 / 64 |
| 80 000 | 20 variables | 24 | 0,9240 | 0,8873 | 9 / 64 |
| 80 000 | Variables réelles | 28 | 0,5215 | 0,4821 | 7 / 64 |

Le [détail par tirage](verification/panels/design_D_by_weight.csv) et la [dispersion](verification/panels/design_D_sensitivity.csv) mesurent la sensibilité à ce choix. Pour toutes les comparaisons principales, on conserve le tirage initial de graine 0. Aucun de ces tirages ne permet d’identifier les poids de l’auteur.

### Le progrès du modèle dépend-il du réseau générateur de D ?

Pour chacune des deux premières répétitions de chaque configuration, les quatre scénarios A, B, C et D ont le même poids. On garde les réponses de A, B et C et on remplace le générateur de D. Chaque tirage est identique aux deux étapes. La dernière colonne compte les tirages alternatifs pour lesquels l’AUPRC globale augmente entre les deux étapes.

| Étude | Jeux par tirage | 80 000 étapes, tirage initial | 80 000 étapes, moyenne des 64 autres | Gain moyen depuis 36 662, autres tirages | Tirages en hausse |
|---|---:|---:|---:|---:|---:|
| Principale | 288 | 0,8028 | 0,7765 | 0,0195 | 64 / 64 |
| 20 variables | 96 | 0,9234 | 0,9142 | 0,0045 | 64 / 64 |
| Variables réelles | 112 | 0,5722 | 0,5624 | 0,0182 | 64 / 64 |

Ces [comparaisons par tirage](verification/panels/design_D_paired.csv) partagent les mêmes données. Leur moyenne mesure la sensibilité au générateur sur ce sous-ensemble. Le résultat du tableau 1 conserve ses 7 200 jeux et son générateur initial.

### Tableau 3 · Sélection parmi 20 variables

Le standard de graine 0 à 80 000 étapes est évalué sur les 2 400 jeux reconstruits. Les intervalles à 95 % portent sur les jeux de test à poids fixes. La dernière colonne soustrait la valeur publiée de la valeur obtenue.

| Mesure | Modèle Colab | Article | Écart |
|---|---:|---:|---:|
| AUPRC | 0,9329 [0,9287 à 0,9371] | 0,916 [0,911 à 0,920] | 0,0169 |
| Variables utiles retrouvées | 0,8145 [0,8061 à 0,8233] | 0,756 [0,747 à 0,766] | 0,0585 |
| Part de fausses découvertes | 0,0770 [0,0715 à 0,0827] | 0,070 [0,065 à 0,075] | 0,0070 |

| Scénario | Jeux | AUPRC obtenue | Article | Écart |
|---|---:|---:|---:|---:|
| A | 600 | 0,9469 | 0,956 | -0,0091 |
| B | 600 | 0,9400 | 0,934 | 0,0060 |
| C | 600 | 0,9047 | 0,892 | 0,0127 |
| D | 600 | 0,9399 | 0,881 | 0,0589 |

Chaque scénario pèse un quart du résultat. L’écart de D contribue donc pour 0,0147 à l’écart global d’AUPRC, à l’arrondi près des valeurs publiées. Cette décomposition décrit où se trouve l’écart. Elle ne suffit pas à en déterminer la cause.

### Sur combien de jeux le modèle standard classe-t-il mieux les variables utiles ?

Chaque ligne compare le standard de graine 0 à une autre méthode sur les mêmes jeux. Une victoire correspond à une AUPRC strictement supérieure. Les égalités sont comptées séparément. L’écart moyen tient aussi compte de losses’ampleur de chaque gain ou perte. Les intervalles à 95 % reposent sur 2 000 rééchantillonnages de paires entières.

**Tableau 15 · 7 200 jeux par méthode**

| Méthode | Victoires | Égalités | Défaites | Écart moyen et intervalle | Écart publié |
|---|---:|---:|---:|---:|---:|
| DART | 6 090 | 884 | 226 | 0,2627 [0,2573 à 0,2681] | 0,254 |
| BART | 6 045 | 888 | 267 | 0,2301 [0,2252 à 0,2347] | 0,216 |
| Lasso | 6 227 | 423 | 550 | 0,2575 [0,2524 à 0,2627] | 0,242 |
| Elastic Net | 6 240 | 413 | 547 | 0,2550 [0,2496 à 0,2602] | 0,263 |
| SCAD | 6 199 | 431 | 570 | 0,2627 [0,2575 à 0,2680] | 0,240 |
| MCP | 6 391 | 421 | 388 | 0,2860 [0,2807 à 0,2917] | 0,244 |
| DC-SIS | 6 770 | 108 | 322 | 0,2642 [0,2600 à 0,2684] | 0,254 |
| HSIC-Lasso | 6 824 | 159 | 217 | 0,2537 [0,2501 à 0,2575] | 0,233 |
| GP-ARD | 6 357 | 423 | 420 | 0,2343 [0,2297 à 0,2387] | 0,250 |
| Group-MCP | 6 846 | 100 | 254 | 0,3542 [0,3486 à 0,3596] | 0,267 |
| LassoNet | 6 823 | 173 | 204 | 0,2867 [0,2823 à 0,2910] | 0,211 |
| Réseau bayésien parcimonieux | 7 141 | 12 | 47 | 0,4923 [0,4873 à 0,4972] | 0,395 |

**Tableau 20 · 2 400 jeux par méthode**

| Méthode | Victoires | Égalités | Défaites | Écart moyen et intervalle | Écart publié |
|---|---:|---:|---:|---:|---:|
| LinearPFN | 1 401 | 570 | 429 | 0,0503 [0,0466 à 0,0540] | 0,050 |
| DART | 1 771 | 534 | 95 | 0,1774 [0,1704 à 0,1847] | 0,173 |
| Lasso | 1 947 | 268 | 185 | 0,2180 [0,2097 à 0,2258] | 0,197 |

Les [différences par méthode](verification/panels/standard_pairs.csv) incluent aussi la valeur p bilatérale du test de Wilcoxon et son logarithme décimal, qui reste lisible quand la valeur calculée est trop petite pour être représentée directement. Les corrections de Holm demandent la famille complète. Les comparaisons avec TabPFN ont leurs propres effectifs et le grand réseau nécessite un entraînement distinct. Les choix de réimplémentation peuvent influencer les écarts, notamment pour Group-MCP et le réseau bayésien parcimonieux.

### Tableaux 15 et 20 · Que montre la première répétition face à TabPFN ?

Ici, TabPFN classe les variables. On compare les AUPRC de sélection sur les mêmes jeux à 4 000 et à 80 000 étapes. Un écart positif favorise SelectPFN. Chaque ligne couvre une répétition de toutes les configurations. Les deux lignes d’une méthode réutilisent les mêmes jeux.

| Méthode | Étapes | Jeux / prévus | AUPRC de SelectPFN | AUPRC de TabPFN | Écart et IC à 95 % | Écart du papier | Victoires / égalités / défaites |
|---|---:|---:|---:|---:|---:|---:|---:|
| Permutation | 4 000 | 144 / 1 440 | 0,6248 | 0,6411 | -0,0163 [-0,0413 à 0,0090] | 0,147 | 61 / 10 / 73 |
| Permutation | 80 000 | 144 / 1 440 | 0,8107 | 0,6411 | 0,1696 [0,1409 à 0,1978] | 0,147 | 111 / 28 / 5 |
| SHAP | 4 000 | 48 / 960 | 0,8284 | 0,8879 | -0,0595 [-0,0788 à -0,0398] | 0,090 | 6 / 6 / 36 |
| SHAP | 80 000 | 48 / 960 | 0,9266 | 0,8879 | 0,0387 [0,0196 à 0,0590] | 0,090 | 28 / 16 / 4 |

La permutation utilise **une composante de TabPFN sur huit** et 144 jeux sur 1 440. SHAP garde les huit composantes, avec 48 jeux sur 960. Les intervalles proviennent de 2 000 rééchantillonnages des paires de scores. Les [résultats par scénario](verification/panels/importance_pairs.csv) restent exploratoires. Les tests à effectif complet et les corrections de Holm des deux tableaux restent à terminer.

#### Tableau 15 · Effet du nombre de composantes de TabPFN

Chaque ligne couvre la première répétition des 48 configurations à nombre de variables fixé. Les deux versions de TabPFN utilisent les mêmes jeux et les mêmes graines de permutation. Les écarts d’AUPRC sont calculés par paire avec un intervalle à 95 %. L’article regroupe les trois tailles sur dix répétitions, soit 1 440 jeux.

| Variables | Jeux | Standard à 80 000 étapes | TabPFN à 1 | TabPFN à 8 | Standard moins TabPFN à 8 | TabPFN à 8 moins TabPFN à 1 |
|---|---:|---:|---:|---:|---:|---:|
| 50 | 48 | 0,8935 | 0,7457 | 0,7781 | 0,1154 [0,0760 à 0,1595] | 0,0324 [0,0066 à 0,0611] |

Ce [contrôle à huit composantes](verification/panels/permutation_ensemble.csv) reste partiel. Il ne contribue pas au test de Holm du tableau 15.

Le [suivi GPU](verification/a100/README.md) distingue les essais de vitesse de l’entraînement du modèle principal. Le [carnet Colab](colab/gpu/SelectPFN_GPU.ipynb) reprend les lots d’origine à 48 067 étapes sur G4, L4 ou T4. La commande `python -m scripts.build_gpu` reconstruit son kit à partir du [point de départ vérifié](colab/a100/SelectPFN-A100-48067.zip).

[Comparaison sur NVIDIA L4](verification/a100/index.html). Le débit a augmenté de **13,6 %** sur les deux séries de validation réunies. Ces mesures incluent la génération des données. Les essais ont utilisé des copies indépendantes.

Une copie du modèle à l’étape 48 067 est passée à des lots de 16 000 cellules pour la suite. Cette [expérience distincte](verification/continuation-transfer.json) a atteint 48 811 étapes. Elle conserve l’état de l’optimiseur et le calendrier du taux d’apprentissage.

[Dix groupes indépendants de cas](verification/panels/full_main_blocks.csv) permettent de vérifier la variabilité d’un test à cinq répétitions par configuration, à poids fixes.

### Comment le changement du mélange d’entraînement affecte-t-il les résultats ?

Les deux modèles adaptés ont reçu 4 000 mises à jour. La variante du tableau 5 retire la famille d’interactions pures, redistribue les poids et désactive le régime d’effets faibles ainsi que l’omission de certains effets principaux. On soustrait son AUPRC à celle du modèle standard adapté sur chaque jeu de données. Un écart positif favorise le modèle principal.

| Scénario | Cas appariés | Principal | Variante | Écart | Intervalle à 95 % |
|---|---:|---:|---:|---:|---:|
| Ensemble | 7 200 | 0,6123 | 0,6116 | 0,0007 | [-0,0009 à 0,0023] |
| A | 1 800 | 0,7375 | 0,7576 | -0,0201 | [-0,0228 à -0,0173] |
| B | 1 800 | 0,7287 | 0,7548 | -0,0260 | [-0,0290 à -0,0232] |
| C | 1 800 | 0,3552 | 0,3072 | 0,0480 | [0,0446 à 0,0517] |
| D | 1 800 | 0,6277 | 0,6267 | 0,0011 | [-0,0014 à 0,0035] |

L’article indique un écart de 0,026 sur l’ensemble et de 0,106 sur C. Les [intervalles appariés](verification/panels/ablation_by_design.csv) reposent sur 2 000 rééchantillonnages des cas, à poids fixes. Ils ne mesurent pas la variation entre entraînements.

### Que gagne le grand modèle adapté sur les mêmes jeux ?

Le standard adapté utilise 4 000 étapes et le grand réseau 6 000. La différence d’AUPRC compare deux entraînements qui diffèrent à la fois par leur architecture et leur durée. Chaque jeu de test compte une fois dans l’intervalle apparié à 95 %.

| Jeux communs | Standard | Grand réseau | Grand moins standard |
|---:|---:|---:|---:|
| [720](budget/report/comparison.csv) | 0,6104 | 0,6445 | 0,0341 [0,0294 à 0,0389] |
| [7 200](extended/comparison.csv) | 0,6123 | 0,6452 | 0,0329 [0,0314 à 0,0344] |
| Article · 7 200 | 0,754 | 0,771 | 0,017 [0,016 à 0,018] |

Les tableaux 2 et 15 reprennent le même contraste. Le papier utilise 80 000 et 120 000 étapes.

### Quelle variation observe-t-on entre les trois entraînements standard ?

Le [tableau 11](extended/comparison.csv) compare les graines 0, 1 et 2. Chaque ligne ci-dessous dispose des effectifs de test de l’article pour les trois réseaux adaptés. Les valeurs sont la moyenne des trois estimations et leur écart-type. Une valeur publiée de 0,000 est arrondie.

| Mesure | Jeux par graine | Adapté · 4 000 étapes | Article · 80 000 étapes |
|---|---:|---:|---:|
| AUPRC globale | 7 200 | 0,6192 ± 0,0061 | 0,750 ± 0,003 |
| Récupération exacte | 7 200 | 0,0112 ± 0,0030 | 0,185 ± 0,007 |
| AUPRC du scénario C | 1 800 | 0,3680 ± 0,0114 | 0,597 ± 0,010 |
| Erreur de calibration | 10 000 | 0,00360 ± 0,00216 | 0,001 ± 0,000 |
| Récupération exacte en C à 800 lignes | 540 | 0,0000 ± 0,0000 | 0,202 ± 0,037 |

La graine 0 seule à 80 000 étapes permet d’évaluer le réseau de référence. Il faut aussi les graines 1 et 2 à la même échelle pour mesurer la variabilité publiée.

### Le modèle retrouve-t-il les six variables utiles du scénario C à 800 lignes ?

La sélection est exacte si les six variables utiles dépassent le seuil de 0,5 et si aucune autre ne le dépasse. Ces mesures portent sur les [mêmes 90 jeux](verification/panels/checkpoint_estimates.csv) à chaque étape, avec cinq répétitions dans chacune des 18 configurations. Les deux dernières colonnes donnent les taux moyens d’oubli parmi les variables utiles et de sélection parmi les variables inutiles.

| Entraînement | Étapes | Sélections exactes | Taux exact | Oublis | Fausses sélections |
|---|---:|---:|---:|---:|---:|
| Adapté | 4 000 | 0 / 90 | 0,0000 | 0,7074 | 0,00559 |
| Principal | 7 698 | 2 / 90 | 0,0222 | 0,3222 | 0,02368 |
| Principal | 21 543 | 5 / 90 | 0,0556 | 0,3296 | 0,00228 |
| Principal | 36 662 | 13 / 90 | 0,1444 | 0,2574 | 0,00186 |
| Principal | 48 067 | 24 / 90 | 0,2667 | 0,2259 | 0,00105 |
| Principal | 80 000 | 27 / 90 | 0,3000 | 0,1852 | 0,00109 |

Pour la graine 0, le tableau 11 du papier donne 0,244 sur 540 jeux après 80 000 étapes. Les [écarts appariés](verification/panels/checkpoint_pairs.csv) portent sur les 90 jeux communs à nos mesures. Plusieurs étapes d’un même entraînement ne constituent qu’une seule graine.

### Quelle différence observe-t-on sur les 9 720 mêmes jeux ?

Le standard à 80 000 mises à jour retrouve exactement les variables utiles dans **4 177 cas sur 9 720**, contre 658 pour la graine 0 adaptée à 4 000 mises à jour. Le premier réussit seul dans 3 553 cas et le second dans 34 cas. La différence vaut 36,20 points de pourcentage [intervalle à 95 % de 35,22 à 37,18]. La durée et la taille des lots changent ensemble.

Sur les 540 jeux C à 800 lignes, le standard trouve la paire d’interaction dans 191 cas. Il retrouve les six variables utiles sans erreur dans **167 cas**, soit 0,3093. L’article donne 0,244 pour la graine 0 du tableau 11. Les [18 groupes des tableaux 4 et 18](verification/panels/standard_support.csv) détaillent les oublis, les fausses sélections et l’effet des probabilités égales à 0,5.

#### Scénario D · Effet du réseau qui génère la réponse

Les poids du réseau qui simule les réponses du scénario D ne sont pas publiés. Nous avons conservé le modèle à 80 000 étapes, les colonnes, les variables actives et le bruit standardisé. Seul le réseau qui génère la réponse change. Chaque tirage est commun aux 36 jeux par taille, issus des deux premières répétitions.

| Lignes | Sélections exactes du tirage initial | Taux initial | Moyenne des 64 autres taux | Étendue des autres taux |
|---:|---:|---:|---:|---:|
| 100 | 1 / 36 | 0,0278 | 0,0026 | 0,0000 à 0,0556 |
| 300 | 11 / 36 | 0,3056 | 0,0551 | 0,0000 à 0,2778 |
| 800 | 24 / 36 | 0,6667 | 0,2639 | 0,0000 à 0,6944 |

Les [65 tirages](verification/panels/design_D_recovery.csv) réutilisent les mêmes jeux. La dispersion décrit la sensibilité à ce choix. Le tirage initial reste celui du résultat principal sur 540 jeux par taille. Les 36 jeux de 800 lignes ont été évalués séparément avec les mêmes 65 générateurs.

### Quelle est l’influence de la fréquence des interactions ?

Les neuf modèles du tableau 6 sont entraînés pendant 2 000 étapes sur les 40 000 prévues dans l’article. Le poids ω est la part des simulations consacrées aux interactions pures. Les six autres familles conservent leurs proportions relatives.

L’AUPRC mesure le classement sur 3 000 cas par modèle. La détection mesure la fraction moyenne des deux variables en interaction retenues au seuil de 0,5 sur les 100 cas à 1 000 lignes avec un rapport signal sur bruit de 20. Elle vaut 0,5 quand une seule des deux variables est retenue dans chaque cas.

| Poids ω | Graine | AUPRC | Article | Détection | Article |
|---:|---:|---:|---:|---:|---:|
| 0 % | 0 | 0,5987 | 0,795 | 0,0000 | 0,09 |
| 1 % | 0 | 0,5814 | 0,810 | 0,0000 | 0,30 |
| 1 % | 1 | 0,5671 | 0,814 | 0,0000 | 0,30 |
| 3 % | 0 | 0,6288 | 0,823 | 0,0000 | 0,32 |
| 3 % | 1 | 0,5653 | 0,825 | 0,0000 | 0,48 |
| 12 % | 0 | 0,6206 | 0,870 | 0,0000 | 0,99 |
| 12 % | 1 | 0,6058 | 0,873 | 0,0000 | 0,99 |
| 30 % | 0 | 0,6597 | 0,901 | 0,0000 | 1,00 |
| 30 % | 1 | 0,6797 | 0,888 | 0,0000 | 1,00 |

Sur les deux configurations du tableau 6, à 800 lignes et un rapport signal sur bruit de 5, puis à 1 000 lignes avec un rapport de 20, chaque modèle utilise les mêmes 200 jeux de données. Aucune des deux variables d’interaction ne dépasse le seuil pour les modèles testés. La plus grande probabilité observée pour ces deux variables vaut 0,2465. Le [décompte par configuration](extended/omega_conditions.csv) indique combien de jeux conduisent à sélectionner zéro, une ou deux des variables après permutation des colonnes.

Les [contrastes appariés](extended/omega_contrasts.csv) comparent les poids à graine fixée et les graines à poids fixé. Leur mesure de détection agrège les 30 configurations. Le [tableau complet](extended/comparison.csv) détaille les autres mesures de l’article.

### Tableau 6 · Que change un entraînement de 40 000 étapes en petits lots ?

**2 variantes sur 9** ont une comparaison complète. Chaque ligne utilise les mêmes 3 000 jeux de test à 2 000 et à 40 000 étapes. Les deux réseaux ont été entraînés séparément avec la même cible de 16 000 cellules. Les colonnes de détection concernent les variables x₃ et x₄ pour les couples de taille d’échantillon et de rapport signal sur bruit indiqués.

| Poids | Graine | Entraînement à 40 000 | AUPRC à 2 000 | AUPRC à 40 000 | Article | Variation et IC à 95 % | Détection à 40 000 / article (800, 5) | Détection à 40 000 / article (1 000, 20) |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0 % | 0 | Apple M5 Pro (bf16) | 0,5987 | 0,7216 | 0,795 | 0,1229 [0,1194 à 0,1263] | 0,005 / 0,01 | 0,000 / 0,09 |
| 30 % | 0 | Apple M5 Pro (bf16) | 0,6597 | 0,8072 | 0,901 | 0,1475 [0,1433 à 0,1519] | 0,100 / 0,89 | 0,210 / 1,00 |

Sur les deux configurations du tableau 6, à 800 lignes et un rapport signal sur bruit de 5, puis à 1 000 lignes avec un rapport de 20, chaque modèle utilise les mêmes 200 jeux de données. Le [décompte par configuration](omega-compact/omega_conditions.csv) indique combien de jeux conduisent à sélectionner zéro, une ou deux des variables après permutation des colonnes.

Les [intervalles appariés](verification/panels/omega_training_pairs.csv) reposent sur 2 000 rééchantillonnages des jeux de test. Ils mesurent l’incertitude pour ces poids précis. Le calendrier d’apprentissage diffère entre les deux séries. Les colonnes de matériel et de précision du fichier apparié permettent de repérer les changements de GPU. Si le matériel change, on ne peut pas attribuer toute la variation à la durée. La [comparaison avec l’article](compare/index.html#prior) et le [rapport complet](omega-compact/index.html) détaillent les seuils de détection.

#### Effet observé sur les mêmes jeux à 40 000 étapes

Chaque ligne soustrait la première mesure de la seconde. À graine 0, on part du poids de 0 %. Pour un changement de graine, le poids reste fixe. La colonne de droite compte les jeux où la seconde mesure est plus élevée, identique ou plus faible.

| Changement | Même matériel et précision | Mesure | Écart et IC à 95 % | Écart dans l’article | Hausse / égalité / baisse |
|---|---|---|---:|---:|---:|
| 0 → 30 % | Oui | AUPRC | 0,0855 [0,0825 à 0,0885] | 0,106 | 2 583 / 25 / 392 |
| 0 → 30 % | Oui | Détection (800, 5) | 0,0950 [0,0550 à 0,1450] | 0,880 | 18 / 81 / 1 |
| 0 → 30 % | Oui | Détection (1 000, 20) | 0,2100 [0,1550 à 0,2700] | 0,910 | 36 / 64 / 0 |

Les [écarts appariés](omega-compact/omega_contrasts.csv) portent sur 3 000 jeux pour l’AUPRC et 100 par condition pour la détection. Chaque jeu garde ses deux décisions sur x₃ et x₄. Les intervalles individuels reposent sur 2 000 rééchantillonnages avec les réseaux fixés, sans correction pour comparaisons multiples. Ils ne mesurent pas la variabilité entre entraînements. Un changement de matériel peut aussi contribuer à l’écart. Les écarts de référence proviennent des chiffres arrondis du tableau 6.

#### Quelle quantité d’information suffit pour détecter les interactions ?

Le seuil correspond au niveau d’information où la courbe ajustée atteint 50 % de détection. Un seuil plus bas indique une détection plus facile. On compare les deux durées pour le produit de x₁ et x₂ et pour le terme sinusoïdal qui dépend de x₃ et x₄.

| Poids | Graine | Paire | 2 000 étapes | 40 000 étapes et IC à 95 % | Article |
|---:|---:|---|---:|---:|---:|
| 0 % | 0 | x₁, x₂ | non atteint | 220,8 [205,2 à 236,1] | 91 |
| 0 % | 0 | x₃, x₄ | non atteint | non atteint | non atteint |
| 30 % | 0 | x₁, x₂ | 148,9 | 79,0 [70,7 à 88,1] | &lt; 56 |
| 30 % | 0 | x₃, x₄ | non atteint | non atteint | 275 |

« Non atteint » signifie que le seuil dépasse la plage testée. Le signe « &lt; » indique un seuil en dessous de la grille. Les effectifs à [2 000 étapes](extended/omega_sweep_counts.csv) et à [40 000 étapes](omega-compact/omega_sweep_counts.csv) distinguent zéro, une ou deux variables détectées dans chaque paire. Les intervalles reposent sur 2 000 rééchantillonnages de jeux entiers, ce qui conserve les deux décisions ensemble.

### Figure 3 · Détection sur toute la grille du scénario C

Le panneau de gauche regroupe les 30 configurations en 20 points selon le produit de la taille d’échantillon et du rapport signal sur bruit. Chaque jeu fournit deux décisions, une pour x₃ et une pour x₄. Les totaux ci-dessous réunissent tous les points de la courbe. Les colonnes du tableau 6 se limitent à deux configurations.

| Étapes | Poids | Graines | Détections mesurées | Détections déduites du graphique | Points de même effectif détecté |
|---:|---:|---:|---:|---:|---:|
| 2 000 | 0 % | 1 / 1 | 20 / 6 000 | 149 / 6 000 | 1 / 20 |
| 2 000 | 1 % | 2 / 2 | 28 / 12 000 | 715 / 12 000 | 0 / 20 |
| 2 000 | 3 % | 2 / 2 | 25 / 12 000 | 955 / 12 000 | 0 / 20 |
| 2 000 | 12 % | 2 / 2 | 29 / 12 000 | 3 978 / 12 000 | 0 / 20 |
| 2 000 | 30 % | 2 / 2 | 33 / 12 000 | 5 415 / 12 000 | 0 / 20 |
| 40 000 | 0 % | 1 / 1 | 91 / 6 000 | 149 / 6 000 | 2 / 20 |
| 40 000 | 30 % | 1 / 2 | 411 / 6 000 | 5 415 / 12 000 | En attente |

Les [effectifs de référence](../reference/figure3_counts.csv) sont reconstitués à partir des ordonnées du graphique et du nombre de décisions. On compare les nombres de détections uniquement quand toutes les graines prévues sont présentes. Un même nombre peut correspondre à des jeux différents. Les mesures à [2 000 étapes](extended/omega_pooled.csv) et à [40 000 étapes](omega-compact/omega_pooled.csv) conservent les deux valeurs de l’indice d’information, celle du graphique et celle du calcul analytique.

### À quel moment le modèle standard détecte-t-il les interactions ?

Chaque colonne reprend les mêmes 20 jeux de données à toutes les étapes. Pour chaque jeu, on compte les deux variables du terme sinusoïdal dont la probabilité d’inclusion dépasse 0,5. Le dénominateur de 40 correspond à 20 paires. Chaque paire reste groupée dans le calcul des [intervalles des écarts](verification/panels/checkpoint_pairs.csv).

| Entraînement | Étapes | 800 lignes, signal/bruit 5 | 1 000 lignes, signal/bruit 20 |
|---|---:|---:|---:|
| Adapté | 4 000 | 0 / 40 | 0 / 40 |
| Principal | 7 698 | 8 / 40 | 8 / 40 |
| Principal | 21 543 | 10 / 40 | 24 / 40 |
| Principal | 36 662 | 22 / 40 | 39 / 40 |
| Principal | 48 067 | 37 / 40 | 40 / 40 |
| Principal | 80 000 | 38 / 40 | 40 / 40 |

La première ligne vient d’un entraînement distinct. Les autres lignes suivent les poids successifs du même réseau. L’article utilise 100 jeux par configuration.

### Tableau 6 · Détection des interactions par le standard à 80 000 étapes

Cette ligne utilise 3 000 jeux reconstruits, soit 100 répétitions des 30 configurations. Les 20 premières répétitions de chaque configuration font partie de ce total. On examine ici les variables x₃ et x₄ du terme sinusoïdal. Le tableau distingue le nombre de jeux où les deux variables sont retenues et la part de variables retrouvées parmi les 200 possibles.

| Lignes | Signal/bruit | Aucune | Une seule | Les deux | Détections | Taux | Article |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 800 | 5 | 3 | 3 | 94 | 191 / 200 | 0,955 | 0,97 |
| 1 000 | 20 | 0 | 0 | 100 | 200 / 200 | 1,000 | 1,00 |

L’AUPRC moyenne est de **0,9202** contre 0,905 dans l’article. Le seuil d’information auquel la probabilité ajustée de détection atteint 50 % vaut **197,6** [186,9 à 208,3], contre 249 [236 à 262]. Chaque rééchantillonnage garde les deux variables du même jeu ensemble. Pour le produit x₁x₂, les seuils sont `<56` dans nos calculs et `<56` dans l’article.

Les [effectifs par configuration](verification/panels/standard_sweep.csv) permettent de retrouver chaque taux. Les variations du poids d’interaction ω demandent des entraînements distincts.

### Fausses découvertes et puissance avec knockoff+

Le réseau du tableau 10 a reçu 3 000 mises à jour. L’article indique 50 000 à 60 000 étapes. Les deux constructions de variables témoins sont testées sur les mêmes 4 800 jeux de données. La construction exacte utilise la covariance connue. La seconde l’estime.

La FDR est la moyenne des fractions de fausses découvertes, avec une fraction nulle pour les sélections vides. La puissance mesure la fraction des variables utiles retrouvées. Au seuil de 10 %, la règle knockoff+ impose au moins dix sélections dès qu’elle en fait une. Avec au plus huit variables utiles, toute sélection non vide contient donc des erreurs.

| Variables utiles | Construction | Cas | Seuil | FDR | Article | Puissance | Article |
|---|---|---:|---:|---:|---:|---:|---:|
| 5 à 8 | Exacte | 3 200 | 10 % | 0,0072 | 0,018 | 0,0097 | 0,04 |
| 5 à 8 | Exacte | 3 200 | 20 % | 0,1198 | 0,148 | 0,2028 | 0,49 |
| 5 à 8 | Estimée | 3 200 | 10 % | 0,0305 | 0,015 | 0,0433 | 0,03 |
| 5 à 8 | Estimée | 3 200 | 20 % | 0,2297 | 0,143 | 0,3310 | 0,48 |
| 20 | Exacte | 1 600 | 10 % | 0,0336 | 0,061 | 0,0649 | 0,47 |
| 20 | Exacte | 1 600 | 20 % | 0,1442 | 0,163 | 0,2530 | 0,64 |
| 20 | Estimée | 1 600 | 10 % | 0,0706 | 0,080 | 0,1237 | 0,51 |
| 20 | Estimée | 1 600 | 20 % | 0,2186 | 0,194 | 0,3321 | 0,66 |

Avec 20 variables utiles, une covariance connue et un seuil de 10 %, le réseau sélectionne au moins une variable sur [227 des 1 600 jeux](extended/knockoff_selection_counts.csv) (14,19 %). Dans ces sélections non vides, la part moyenne de fausses découvertes atteint 23,70 %. En incluant les jeux sans sélection, la FDR vaut 3,36 %. La puissance tient également compte des jeux sans sélection.

### Les probabilités annoncées correspondent-elles aux fréquences observées ?

Les tableaux 8 et 17 regroupent les variables par probabilité prédite, en dix classes de même effectif à une unité près. L’erreur de calibration (ECE) est la moyenne pondérée des écarts absolus entre la probabilité annoncée et la fréquence observée. Le maximum indique le plus grand de ces écarts. Une ECE de 0,01 représente un point de pourcentage.

| Entraînement | Étapes | Cas | ECE | Maximum | AUPRC | Groupes à ±0,05 |
|---|---:|---:|---:|---:|---:|---:|
| Adapté · large | 6 000 | 1 000 | 0,00135 | 0,00381 | 0,5818 | 10 / 10 |
| Adapté · main-0 | 4 000 | 1 000 | 0,00366 | 0,01310 | 0,5468 | 10 / 10 |
| Adapté · large | 6 000 | 10 000 | 0,00108 | 0,00672 | 0,5626 | 10 / 10 |
| Adapté · main-0 | 4 000 | 10 000 | 0,00446 | 0,01916 | 0,5317 | 10 / 10 |
| Intermédiaire · main-0 | 36 662 | 10 000 | 0,00346 | 0,01691 | 0,6690 | 10 / 10 |
| Principal · main-0 | 80 000 | 10 000 | 0,00067 | 0,00279 | 0,6869 | 10 / 10 |

La dernière colonne compte les groupes définis par le nombre de lignes, le nombre de variables ou leur dépendance, où chaque classe a un écart inférieur ou égal à 0,05. L’article donne une ECE de 0,0005 et une AUPRC de 0,691 pour le modèle standard final. Ici, l’AUPRC classe ensemble les variables de tous les cas. Le tableau 1 calcule l’AUPRC pour chaque cas puis en prend la moyenne.

Sur les 1 083 752 probabilités du modèle final, certaines sont identiques. Si l’on change l’ordre des ex æquo à la frontière des classes, l’écart maximal sur l’ensemble peut atteindre 0,00320. Dans 10 des [10 groupes](verification/panels/final_calibration_strata.csv), l’écart reste inférieur ou égal à 0,05 quel que soit cet ordre. Le [calcul par classe](verification/panels/final_calibration_ties.csv) donne les bornes. Un autre contrôle [fait varier le nombre de classes](verification/panels/final_calibration_bins.csv).

La [figure 4](verification/panels/final_reliability.csv) utilise dix intervalles de largeur 0,1. Ses points et barres d’erreur permettent de reconstituer 1 060 307 probabilités dont 46 517 variables actives pour l’article. Nos 10 000 simulations contiennent 1 083 752 probabilités dont 45 447 variables actives. Les deux échantillons diffèrent donc malgré le même nombre de simulations. Avec ce découpage, l’erreur moyenne pondérée atteint 0,000715 ici et environ 0,000443 d’après la figure. Ces deux valeurs dépendent du découpage et se lisent séparément de l’ECE du tableau 8.

Le [reste du tableau 17](verification/panels/final_calibration_latent.csv) décrit 16 groupes définis à partir du simulateur. Les trois lignes correspondant à un signal nul, à la famille nulle et à zéro variable active portent sur les mêmes cas. Ces groupes sont exclus du décompte des 10 groupes observables.

### Tests sur les données OpenML

Le tableau 12 utilise des données réelles avec une réponse simulée et des variables actives connues. Le tableau 13 conserve la réponse observée et ajoute des variables sans signal. Chaque extension conserve les poids du modèle adapté et tous les cas du test initial.

| Tableau | Modèle | Mesure | Nombre de cas | Test initial | Test complet | Article |
|---:|---|---|---:|---:|---:|---:|
| 12 | Standard | AUPRC | 280 → 1 400 | 0,3687 | 0,3727 | 0,517 |
| 12 | Standard | Part de fausses découvertes | 280 → 1 400 | 0,3489 | 0,3335 | 0,21 |
| 12 | Grand | AUPRC | 280 → 1 400 | 0,4177 | 0,4198 | 0,535 |
| 12 | Grand | Part de fausses découvertes | 280 → 1 400 | 0,3031 | 0,2823 | 0,23 |
| 13 | Standard | Part de variables ajoutées | 70 → 350 | 0,0333 | 0,0267 | 0,116 |
| 13 | Standard | RMSE / TabPFN | 70 → 350 | 1,4339 | 1,3859 | 1,325 |
| 13 | Grand | Part de variables ajoutées | 70 → 350 | 0,0464 | 0,0293 | 0,110 |
| 13 | Grand | RMSE / TabPFN | 70 → 350 | 1,3867 | 1,3421 | 1,299 |

La RMSE est la racine de l’erreur quadratique moyenne. On calcule la moyenne géométrique des rapports entre la RMSE de SelectPFN et celle de TabPFN sur chaque cas. Au-dessus de 1, TabPFN prédit mieux. Les [mesures détaillées](verification/panels/extended_results.csv) séparent les cas initiaux des cas supplémentaires.

### Tableau 13 · Sur quels jeux les prédictions sont-elles plus précises ?

Chaque modèle est testé sur les mêmes 350 découpages de quatre jeux OpenML. Pour les 118 anciens résultats de TabPFN sans empreinte de test, une seconde exécution a retrouvé les mêmes erreurs et permis de vérifier les observations réservées au test. Chaque découpage est compté une seule fois. La prédiction est une moyenne sur 64 tirages. La sélection au seuil de 0,5 peut être vide même si cette moyenne utilise plusieurs variables.

| Modèle | Étapes | RMSE inférieure à TabPFN | Sélection vide | RMSE / TabPFN et intervalle à 95 % |
|---|---:|---:|---:|---:|
| Standard adapté | 4 000 | 67 / 350 | 119 / 350 | 1,3859 [1,3071 à 1,4719] |
| Grand adapté | 6 000 | 63 / 350 | 112 / 350 | 1,3421 [1,2775 à 1,4173] |
| Standard intermédiaire | 36 662 | 60 / 350 | 86 / 350 | 1,2411 [1,1965 à 1,2871] |
| Standard final | 80 000 | 66 / 350 | 48 / 350 | 1,2270 [1,1825 à 1,2738] |

| Jeu de données | Découpages | 4 000 étapes | 6 000 étapes | 36 662 étapes | 80 000 étapes |
|---|---:|---:|---:|---:|---:|
| superconduct | 100 | 1,3140 | 1,2766 | 1,2171 | 1,1776 |
| tecator | 50 | 5,0918 | 4,1844 | 2,7829 | 2,8164 |
| topo_2_1 | 100 | 1,0007 | 0,9977 | 1,0135 | 1,0065 |
| us_crime | 100 | 1,0562 | 1,0751 | 1,0349 | 1,0287 |

Les colonnes indiquent le rapport des erreurs pour chaque source. Les [valeurs par jeu](verification/panels/response_pairs.csv) incluent les erreurs, le nombre de variables retenues et les variables ajoutées par permutation. Les découpages d’une même source se recoupent. Ces intervalles décrivent les découpages testés à poids fixes.

### Que changent les dernières étapes sur OpenML ?

Les mêmes données et découpages servent à évaluer les poids de la graine 0 à 36 662 et 80 000 étapes. La colonne « Variation » donne la valeur finale moins la valeur intermédiaire. Pour la RMSE, elle donne le rapport des erreurs en moyenne géométrique. Un rapport inférieur à 1 indique une erreur plus faible à la fin de l’entraînement.

| Tableau | Mesure | Cas | Variation et intervalle à 95 % | Baisses | Égalités | Hausses |
|---:|---|---:|---:|---:|---:|---:|
| 12 | AUPRC | 1 400 | 0,0238 [0,0203 à 0,0273] | 474 | 38 | 888 |
| 12 | Part de fausses découvertes | 1 400 | -0,0258 [-0,0385 à -0,0133] | 353 | 809 | 238 |
| 13 | Part de copies retenues | 350 | 0,0562 [0,0339 à 0,0785] | 8 | 298 | 44 |
| 13 | RMSE finale / intermédiaire | 350 | 0,9887 [0,9843 à 0,9935] | 240 | 0 | 110 |

Les [variations par jeu](verification/panels/openml_changes.csv) utilisent 2 000 rééchantillonnages appariés. Les intervalles décrivent ces découpages pour une seule trajectoire d’entraînement. Une hausse de l’AUPRC améliore le classement. Une baisse de la part de copies peut aussi refléter des sélections plus souvent vides.

### Tableau 9 · Prédiction par rapport à TabPFN

Dans chacune des 144 configurations, on divise l’erreur quadratique moyenne sous racine (RMSE) de SelectPFN, moyennée sur les répétitions, par celle de TabPFN. La moyenne géométrique de ces 144 rapports est inférieure à 1 si SelectPFN prédit mieux dans l’ensemble. Le calcul utilise 64 tirages de sous-ensembles et huit composantes pour TabPFN. Le tableau indique combien de configurations dépassent un rapport de 1,05, ainsi que le rapport maximal.

| Réseau | Étapes | Répétitions | Rapport et IC à 95 % | Au-dessus de 1,05 | Maximum |
|---|---:|---:|---:|---:|---:|
| Standard du papier | 80 000 | 50 | 0,946 [0,936 à 0,955] | 0 / 144 | 1,039 |
| Grand du papier | 120 000 | 50 | 0,950 [0,936 à 0,963] | 7 / 144 | 1,229 |
| Standard adapté | 4 000 | 1 | 1,1930 [1,1673 à 1,2220] | 115 / 144 | 1,7088 |
| Grand adapté | 6 000 | 1 | 1,1459 [1,1252 à 1,1679] | 103 / 144 | 1,5105 |
| Lots d’origine | 7 698 | 1 | 1,0485 [1,0352 à 1,0623] | 61 / 144 | 1,3891 |
| Lots d’origine | 21 543 | 1 | 1,0035 [0,9921 à 1,0139] | 24 / 144 | 1,2566 |
| Lots d’origine | 36 662 | 1 | 0,9713 [0,9587 à 0,9821] | 13 / 144 | 1,1071 |
| Lots d’origine | 48 067 | 1 | 0,9590 [0,9452 à 0,9707] | 7 / 144 | 1,0943 |
| Lots d’origine | 80 000 | 1 | 0,9468 [0,9328 à 0,9593] | 4 / 144 | 1,0596 |
| Standard adapté | 4 000 | 5 | 1,1915 [1,1653 à 1,2191] | 116 / 144 | 1,5977 |
| Grand adapté | 6 000 | 5 | 1,1454 [1,1249 à 1,1671] | 94 / 144 | 1,4697 |
| Lots d’origine | 80 000 | 5 | 0,9515 [0,9418 à 0,9606] | 0 / 144 | 1,0353 |
| Standard adapté | 4 000 | 10 | 1,1891 [1,1631 à 1,2160] | 112 / 144 | 1,5924 |
| Grand adapté | 6 000 | 10 | 1,1435 [1,1241 à 1,1641] | 95 / 144 | 1,4567 |
| Lots d’origine | 80 000 | 10 | 0,9498 [0,9397 à 0,9588] | 0 / 144 | 1,0290 |
| Standard adapté | 4 000 | 15 | 1,1889 [1,1631 à 1,2150] | 113 / 144 | 1,5533 |
| Grand adapté | 6 000 | 15 | 1,1436 [1,1244 à 1,1639] | 96 / 144 | 1,4567 |
| Lots d’origine | 80 000 | 15 | 0,9509 [0,9412 à 0,9596] | 0 / 144 | 1,0347 |

Chaque extension contient les répétitions précédentes. Les intervalles reposent sur 2 000 rééchantillonnages des [144 configurations](verification/panels/table9_settings.csv). Avec peu de répétitions, les moyennes par configuration et leur maximum sont plus variables. Les [six mesures](verification/panels/table9_estimates.csv) comprennent aussi la comparaison sur les vraies variables et le score CRPS de la distribution prédictive. Le [diagnostic par jeu](verification/panels/tab_prediction_pairs.csv) fait séparément la moyenne géométrique des rapports individuels sur les mêmes données.

#### Dans quels scénarios SelectPFN prédit-il mieux que TabPFN ?

Les deux réseaux de graine 0 utilisent les **2 160 mêmes jeux** et les mêmes prédictions de TabPFN. Pour chaque réseau, on compte les configurations où son erreur moyenne est strictement inférieure à celle de TabPFN. Le rapport résume les erreurs relatives par moyenne géométrique sur les configurations.

| Scénario | Jeux | Rapport à 4 000 étapes | Meilleur à 4 000 | Rapport à 80 000 étapes | Meilleur à 80 000 |
|---|---:|---:|---:|---:|---:|
| A | 540 | 1,2241 | 0 / 36 | 0,9862 | 23 / 36 |
| B | 540 | 1,1766 | 0 / 36 | 0,9498 | 34 / 36 |
| C | 540 | 1,1543 | 1 / 36 | 0,8931 | 36 / 36 |
| D | 540 | 1,2020 | 0 / 36 | 0,9774 | 33 / 36 |
| Ensemble | 2 160 | 1,1889 | 1 / 144 | 0,9509 | 126 / 144 |

Le modèle à 4 000 étapes utilise des lots réduits. L’autre suit le calendrier complet du papier. La taille des lots, la durée de l’entraînement et le matériel changent ensemble. Cette comparaison ne permet pas d’isoler l’effet de chacun.

### Tableau 9 · Coût de la sélection et qualité de la distribution prédictive

Ces deux mesures utilisent les **7 200 jeux** du test, soit 50 répétitions dans chacune des 144 configurations. Elles se calculent avec SelectPFN seul. Le nombre de répétitions communes avec TabPFN figure dans la comparaison précédente.

Le premier rapport compare l’erreur de prédiction avec les variables retenues au seuil de 0,5 (MPM) à celle obtenue en donnant les vraies variables au même réseau. Un rapport de 1,10 correspond à un surcroît d’erreur de 10 %. Le score CRPS compare la distribution prédite par le mélange de 64 sous-ensembles à la réponse observée. Une valeur plus faible est préférable pour les deux mesures.

| Réseau | Étapes | RMSE MPM / vraies variables | Article | CRPS | Article |
|---|---:|---:|---:|---:|---:|
| [Standard adapté](extended/comparison.csv) | 4 000 | 1,1094 | 1,087 | 1,4708 | 1,228 |
| [Standard](report/comparison.csv) | 80 000 | 1,0887 | 1,087 | 1,2386 | 1,228 |

### Tableau 9 · Comparaison directe des trois entraînements

Les trois réseaux ont prédit les réponses sur les **mêmes 4 320 jeux**, soit 30 répétitions des 144 configurations. Le rapport divise l’erreur de prédiction du premier modèle par celle du second. Une valeur inférieure à 1 donne l’avantage au premier.

| Premier modèle et étapes | Second modèle et étapes | Rapport des RMSE et IC à 95 % | Configurations gagnées | Jeux gagnés |
|---|---|---:|---:|---:|
| Standard Colab · 80 000 | Grand adapté · 6 000 | 0,8331 [0,8148 à 0,8524] | 144 / 144 | 4 093 / 4 320 |
| Grand adapté · 6 000 | Standard adapté · 4 000 | 0,9620 [0,9565 à 0,9678] | 136 / 144 | 3 648 / 4 320 |
| Standard Colab · 80 000 | Standard adapté · 4 000 | 0,8015 [0,7808 à 0,8210] | 144 / 144 | 4 151 / 4 320 |

On calcule d’abord la moyenne des erreurs de chaque modèle dans une configuration, puis la moyenne géométrique des 144 rapports. Les intervalles reposent sur 2 000 rééchantillonnages des configurations. Les [comparaisons appariées](verification/panels/prediction_training.csv) complètent celles avec TabPFN. La taille du réseau, la durée de l’entraînement et les volumes simulés varient selon les essais. Ces résultats ne permettent pas d’isoler l’effet de la taille.

### Prédiction sur les six scénarios du tableau 19

La référence par moindres carrés connaît les variables actives. Nous avons refait ses 9 720 ajustements et vérifié les erreurs enregistrées. Les comparaisons utilisent les mêmes données d’entraînement et les mêmes 256 lignes de test par cas. Un rapport inférieur à 1 indique une erreur de prédiction plus faible pour SelectPFN.

| Modèle | Étapes | Répétitions | Cas | RMSE SelectPFN / référence | Intervalle à 95 % |
|---|---:|---:|---:|---:|---:|
| Standard adapté | 4 000 | 1 | 324 | 1,1490 | 1,1236 à 1,1765 |
| Standard adapté | 4 000 | 30 | 9 720 | 1,1491 | 1,1442 à 1,1538 |
| Grand adapté | 6 000 | 1 | 324 | 1,0836 | 1,0600 à 1,1077 |
| Grand adapté | 6 000 | 5 | 1 620 | 1,0852 | 1,0748 à 1,0960 |
| Lots d’origine | 7 698 | 1 | 324 | 0,9814 | 0,9584 à 1,0045 |
| Lots d’origine | 21 543 | 1 | 324 | 0,9315 | 0,9113 à 0,9525 |
| Lots d’origine | 36 662 | 1 | 324 | 0,9092 | 0,8878 à 0,9299 |
| Lots d’origine | 48 067 | 1 | 324 | 0,8994 | 0,8778 à 0,9203 |
| Lots d’origine | 80 000 | 1 | 324 | 0,8898 | 0,8676 à 0,9114 |
| Lots d’origine | 80 000 | 30 | 9 720 | 0,8928 | 0,8889 à 0,8965 |

Cette synthèse complémentaire présente la moyenne géométrique des rapports et un intervalle obtenu par 2 000 rééchantillonnages des cas appariés à poids fixes. Le [détail par scénario et nombre de lignes](verification/panels/support_prediction_pairs.csv) donne aussi les erreurs divisées par l’écart type du bruit, comme dans le tableau 19. L’article prévoit 30 répétitions par configuration.

#### Que change l’entraînement principal à données de test identiques ?

Les deux réseaux de graine 0 ont prédit les mêmes **9 720 cas** du tableau 19 (30 répétitions sur 30 par configuration). Le rapport divise l’erreur du modèle à 80 000 étapes par celle du modèle adapté à 4 000 étapes. Un rapport inférieur à 1 favorise le modèle à 80 000 étapes.

| Variables utilisées pour prédire | Rapport des RMSE | Intervalle à 95 % |
|---|---:|---:|
| Chaque réseau combine 64 sélections tirées selon ses probabilités | 0,7770 | 0,7744 à 0,7797 |
| Les deux réseaux reçoivent les vraies variables actives | 0,8016 | 0,7991 à 0,8041 |

La seconde ligne mesure l’écart qui subsiste quand les deux réseaux connaissent les variables utiles. La taille des lots et la durée de l’entraînement changent ensemble. Ces résultats ne permettent donc pas d’isoler l’effet de chacune. Les deux lignes utilisent les mêmes 2 000 rééchantillonnages appariés. Ce [contrôle complémentaire par scénario](verification/panels/support_prediction_training.csv) ne compte aucune nouvelle simulation.

### Processus gaussiens

Le tableau 7 compare les probabilités d’inclusion à une référence calculée par énumération. L’erreur absolue moyenne doit être faible et l’accord sur l’ensemble des variables doit être élevé.

| Modèle adapté sur 500 cas | Étapes dans l’article | Erreur moyenne | Article | Accord | Article |
|---|---:|---:|---:|---:|---:|
| Standard · 1 250 étapes | 25 000 | 0,3995 | 0,047 | 0,1840 | 0,780 |
| Standard · 5 000 étapes | 100 000 | 0,2306 | 0,037 | 0,4240 | 0,820 |
| Grand · 4 000 étapes | 80 000 | 0,2518 | 0,028 | 0,3840 | 0,846 |

[Détail par durée d’entraînement](verification/panels/gp_schedules.csv). Les premiers tests utilisent 500 cas. Les extensions à 2 000 cas sont présentées séparément.

Les résultats suivants portent sur les 2 000 cas du protocole de test. La cible d’entraînement reste fixée à 16 000 cellules par mise à jour.

| Modèle | Étapes | Erreur moyenne | Accord | Accord si la référence sélectionne au moins une variable |
|---|---:|---:|---:|---:|
| Standard | 1 250 | 0,3981 | 0,1890 | 0,0000 |
| Standard | 5 000 | 0,2360 | 0,4115 | 0,3718 |
| Grand | 4 000 | 0,2567 | 0,3645 | 0,3231 |
| Standard | 25 000 | 0,1502 | 0,5885 | 0,5364 |

#### Tableau 7 · Réseau standard avec des lots de 16 000 cellules

Les étapes 25 000 et 100 000 correspondent à deux évaluations du même entraînement. Seule la première évaluation est disponible.

Les intervalles à 95 % portent sur les jeux de test. L’accord exige de retrouver exactement l’ensemble des variables dont la probabilité d’inclusion dépasse 0,5 dans la référence exacte. La mesure hors des cas proches du seuil garde les jeux où toutes les probabilités de référence s’écartent d’au moins 0,1 de ce seuil. La référence aléatoire redistribue les erreurs observées entre les variables et tire leurs signes au hasard.

| Étapes | Mesure | Jeux | Mesure et intervalle | Article |
|---:|---|---:|---:|---:|
| 25 000 | Erreur absolue des probabilités d’inclusion | 2 000 | 0,1502 [0,1438 à 0,1568] | 0,047 [0,046 à 0,049] |
| 25 000 | Accord sur l’ensemble de variables | 2 000 | 0,5885 [0,5670 à 0,6110] | 0,780 [0,762 à 0,799] |
| 25 000 | Accord hors des cas proches du seuil | 1 709 | 0,6793 [0,6571 à 0,7016] | 0,875 [0,860 à 0,891] |
| 25 000 | Accord de la référence aléatoire | 2 000 | 0,6955 [0,6755 à 0,7165] | 0,832 [0,816 à 0,848] |
| 25 000 | Surcroît de perte logarithmique | 2 000 | 0,1007 | 0,036 |

Chaque jeu de test compte une seule fois. Un oubli désigne une variable retenue par la référence exacte que le réseau écarte. Un ajout désigne le cas inverse. La référence est la sélection calculée par énumération, qui peut différer des variables actives de la simulation.

| Étapes | Accord exact | Oublis seuls | Ajouts seuls | Oublis et ajouts | Total |
|---:|---:|---:|---:|---:|---:|
| 25 000 | 1 177 | 515 | 213 | 95 | 2 000 |

La [comparaison avec l’article](compare/index.html#gp) et le [rapport du tableau 7](gp-compact/index.html) utilisent la même référence exacte que les [comparaisons appariées entre calendriers](verification/panels/gp_schedule_pairs.csv). Les lots réduits limitent le volume d’entraînement à chaque étape.

Sur les 2 000 mêmes jeux, de combien varie l’accord exact ? Les écarts sont exprimés en points de pourcentage. Les intervalles à 95 % proviennent d’un rééchantillonnage des jeux par paires.

| Comparaison | Étapes | Variation de l’accord | Intervalle à 95 % |
|---|---:|---:|---:|
| Deux entraînements | 1 250 → 25 000 | +39,95 | [37,55 à 42,50] |

## Dans quelle mesure les chiffres coïncident-ils ?

- Le protocole adapté fournit **848 des 848 estimations**. 36 respectent l’arrondi ou l’inégalité publiée. Sur les 834 estimations avec toutes les statistiques associées, 30 satisfont aussi ces comparaisons.
- À l’échelle d’origine, **49 des 436 estimations entièrement comparables** concordent avec toutes leurs statistiques associées. Ces résultats incluent des méthodes de référence. Les comptes des différents protocoles se recoupent.
- Les 848 estimations comptent les répétitions entre tableaux. Les effectifs sont suivis séparément. Un accord après arrondi ne prouve pas une identité des valeurs avant arrondi.
- Les [sources publiques](verification/public_material.json) consultées ne fournissent ni les poids de l’auteur ni la convention exacte de hachage des simulations. Le tirage des poids du réseau du scénario D reste inconnu. Le texte et le tableau 20 donnent deux bornes différentes pour la même comparaison avec LinearPFN, 0,054 et 0,053.

## Budget et reprise

Au relevé du 29/12/2026 à 07 h 05 UTC, le journal comptait 19 sessions libérées. La durée des connexions et leurs tarifs donnent une consommation estimée de **99,14 unités** sur les 150 autorisées. Pour respecter le plafond, le calcul retient **99,77 unités** en tenant aussi compte de la variation du solde disponible. Après une réserve de 8 unités, le [budget disponible](verification/a100/allowance.json) est estimé à 42,23 unités.

1. Pour recalculer les résultats sans entraînement, ouvrez [le notebook CPU](../SelectPFN_Replay.ipynb) dans Colab avec le fichier **SelectPFN-records.zip** de la même version.
2. Pour reproduire le protocole adapté, utilisez [le notebook de budget](../SelectPFN_Budget.ipynb). Vérifiez le tarif et le temps restant avant toute utilisation payante.
3. L’entraînement du modèle standard est terminé. Les poids de l’étape 80 000 servent aux évaluations finales. Le [carnet à petits lots](colab/SelectPFN_Continue.ipynb) concerne la branche séparée issue de l’étape 48 067. Les poids sont archivés séparément des mesures.
4. Le [carnet L4 du tableau 6](colab/omega/SelectPFN-omega-L4-30ba695c1062.ipynb) entraîne les variantes dans l’ordre prévu avec le profil `compact`. Le nombre de modèles, la durée maximale et le plafond commun à la session sont réglables avant le lancement. Déconnectez le GPU après avoir récupéré les sauvegardes.

## Couverture détaillée

| Modèle | Mises à jour vérifiées | Objectif adapté |
|---|---:|---:|
| main-0 | 4 000 | 4 000 |
| main-1 | 4 000 | 4 000 |
| main-2 | 4 000 | 4 000 |
| large | 6 000 | 6 000 |
| ablation | 4 000 | 4 000 |
| omega-00-0 | 2 000 | 2 000 |
| omega-01-0 | 2 000 | 2 000 |
| omega-01-1 | 2 000 | 2 000 |
| omega-03-0 | 2 000 | 2 000 |
| omega-03-1 | 2 000 | 2 000 |
| omega-12-0 | 2 000 | 2 000 |
| omega-12-1 | 2 000 | 2 000 |
| omega-30-0 | 2 000 | 2 000 |
| omega-30-1 | 2 000 | 2 000 |
| knockoff | 3 000 | 3 000 |
| gp | 5 000 | 5 000 |
| gp-large | 4 000 | 4 000 |

Le [registre des évaluations](budget/report/panel_coverage.csv) indique les cas terminés et restants pour chaque étude et chaque méthode. La [comparaison complète](compare/results.csv) conserve les résultats sans arrondi, les effectifs et les absences de mesure.
