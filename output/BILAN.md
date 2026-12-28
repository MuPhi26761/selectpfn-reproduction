# SelectPFN · Bilan de la reproduction

Cette version correspond à l’archive de mesures `7c651fe3bb6c87a4…`. Les chiffres ci-dessous concernent les résultats sauvegardés et vérifiés. Un calcul encore en cours peut être plus avancé.

**Le rendu des 59 pages a été reproduit. Les résultats expérimentaux diffèrent encore.** Le [contrôle du PDF](../reference/render_audit.json) compare le texte et les pixels à 144 ppp. Le recalcul indépendant des tableaux et figures à partir des données sauvegardées a reproduit les fichiers numériques de cette version à l’octet près.

[Comparer les résultats](compare/index.html) · [Tableaux et figures en PDF](pdf/SelectPFN-comparison.pdf) · [Tableau de bord](budget/index.html) · [Rapport de recherche](pdf/SelectPFN-independent.pdf)

## Entraînement principal et entraînements adaptés

À chaque étape, le réseau analyse un lot de tableaux simulés. Il apprend à reconnaître les variables utiles et à prédire la réponse sur de nouvelles lignes, puis ajuste ses poids une fois. Le nombre de cellules d’un tableau est le produit du nombre de lignes par le nombre de variables. Le nombre de tableaux par lot varie selon leur taille.

Les deux entraînements ci-dessous ont la même architecture et la même graine aléatoire. Chacun possède ses propres poids et son propre compteur. Leurs étapes ne s’additionnent pas.

| Entraînement de `main-0` | Étapes vérifiées | Étapes prévues | Cellules visées par lot | Tableaux vus |
|---|---:|---:|---:|---:|
| Principal | 67 912 | 80 000 | 350 000 | 9 176 384 |
| Adapté | 4 000 | 4 000 | 16 000 | 24 332 |

Sur l’ensemble du [plan d’entraînement](budget/training.csv), le modèle standard adapté traite environ 0,39 % des cellules du modèle principal. Le temps de calcul dépend également des dimensions de chaque tableau.

Un entraînement est terminé lorsque les poids ont été vérifiés à la dernière étape prévue. Une évaluation est terminée lorsque tous ses cas ont été mesurés. Un modèle peut avoir plusieurs évaluations. La concordance des résultats avec l’article se mesure séparément.


## Quelle partie des tableaux dépend du modèle standard de graine 0 ?

Les 9 séries de tests de ce modèle prévoient 50 990 évaluations en comptant séparément la sélection et la prédiction sur des jeux communs. Le [détail par indicateur](verification/standard_scope.csv) recense **230 indicateurs répartis sur 16 tableaux** où le modèle standard est le sujet principal. Les 848 indicateurs de l’article incluent des répétitions entre tableaux. Chaque estimation est regroupée avec son intervalle ou son erreur standard éventuels. Les effectifs et les paramètres du tableau 14 sont exclus.

| Données nécessaires en plus des poids finaux et de leurs tests | Indicateurs |
|---|---:|
| Aucune méthode concurrente | 174 |
| Comparaison dont la méthode de référence a tous ses cas | 31 |
| Comparaison dont la méthode de référence a encore des cas manquants | 8 |
| Correction de Holm sur toute la famille, y compris le grand réseau | 17 |

Avec les références déjà disponibles, 205 indicateurs peuvent être étudiés dès que les évaluations correspondantes du standard sont complètes. Les comparaisons incomplètes concernent `tab_all`, `tab_perm`, `tab_shap`. Le rapport principal en contient actuellement **0** à l’échelle de référence, dont **0** concordent à la précision affichée, incertitude comprise. Les essais réduits et les mesures intermédiaires sont exclus de ce décompte.

## Avancement du protocole adapté

| Travail | Terminé | Prévu |
|---|---:|---:|
| Entraînements | 16 | 17 |
| Mises à jour des paramètres | 50 500 | 52 000 |
| Évaluations des modèles | 35 | 44 |
| Cas mesurés pour ces modèles | 23 938 | 28 936 |
| Comparaisons avec les autres méthodes | 42 | 42 |
| Cas mesurés pour les comparaisons | 18 906 | 18 906 |

**29 des 44 évaluations** ont aussi atteint l’[effectif de test de l’article](extended/coverage.csv) avec les mêmes poids adaptés. Elles représentent 120 090 observations, dont 17 650 déjà comptées dans les tests initiaux. Un cas testé sur deux modèles donne deux observations. Les extensions ne demandent aucun nouvel entraînement.

Chaque entraînement adapté conserve les dimensions du réseau, les familles de simulations et les tailles maximales de tableaux. Il utilise 5 % des mises à jour avec une cible de 16 000 cellules par lot au lieu de 350 000. Le coût d’une mise à jour dépend des dimensions et du modèle.

### Que comptent les 17 entraînements adaptés ?

Chaque ligne regroupe des modèles avec le même calendrier. Les deux dernières colonnes indiquent les nombres d’étapes prévus par modèle. Pour les lots d’origine, le protocole vise 350 000 cellules, au milieu de la plage de 300 000 à 400 000 de l’article. La variante du mélange reprend la durée standard par hypothèse. Pour knockoff+, le plan retient la borne haute de la plage de 50 000 à 60 000 étapes.

| Famille | Adaptés terminés | Étapes adaptées | Étapes de référence |
|---|---:|---:|---:|
| Standard, graines 0, 1 et 2 | 3 / 3 | 4 000 | 80 000 |
| Grand réseau | 0 / 1 | 6 000 | 120 000 |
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
| Lots d’origine | 7 698 | 0,7120 | 0,7149 |
| Lots d’origine | 21 543 | 0,7333 | 0,7394 |
| Lots d’origine | 36 662 | 0,7754 | 0,7805 |
| Lots d’origine | 48 067 | 0,7809 | 0,7845 |

Pour les trois graines d’entraînement, la moyenne des modèles adaptés passe de **0,6171** à **0,6192** en étendant le test. La moyenne publiée au tableau 11 est de **0,750**. L’augmentation du nombre de cas modifie peu la moyenne.

L’entraînement principal sur Colab avec les lots d’origine a été vérifié jusqu’à **67 912 étapes sur 80 000**. Le tableau 1 indique 0,754 pour le modèle final. Les mesures intermédiaires ne permettent pas de conclure sur la valeur finale.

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

### Quelle variation observe-t-on entre les trois entraînements standard ?

Le [tableau 11](extended/comparison.csv) compare les graines 0, 1 et 2. Chaque ligne ci-dessous dispose des effectifs de test de l’article pour les trois réseaux adaptés. Les valeurs sont la moyenne des trois estimations et leur écart-type. Une valeur publiée de 0,000 est arrondie.

| Mesure | Jeux par graine | Adapté · 4 000 étapes | Article · 80 000 étapes |
|---|---:|---:|---:|
| AUPRC globale | 7 200 | 0,6192 ± 0,0061 | 0,750 ± 0,003 |
| Récupération exacte | 7 200 | 0,0112 ± 0,0030 | 0,185 ± 0,007 |
| AUPRC du scénario C | 1 800 | 0,3680 ± 0,0114 | 0,597 ± 0,010 |
| Erreur de calibration | 10 000 | 0,00360 ± 0,00216 | 0,001 ± 0,000 |

La graine 0 seule à 80 000 étapes permet d’évaluer le réseau de référence. Il faut aussi les graines 1 et 2 à la même échelle pour mesurer la variabilité publiée.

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

### À quel moment le modèle standard détecte-t-il les interactions ?

Chaque colonne reprend les mêmes 20 jeux de données à toutes les étapes. Pour chaque jeu, on compte les deux variables du terme sinusoïdal dont la probabilité d’inclusion dépasse 0,5. Le dénominateur de 40 correspond à 20 paires. Chaque paire reste groupée dans le calcul des [intervalles des écarts](verification/panels/checkpoint_pairs.csv).

| Entraînement | Étapes | 800 lignes, signal/bruit 5 | 1 000 lignes, signal/bruit 20 |
|---|---:|---:|---:|
| Adapté | 4 000 | 0 / 40 | 0 / 40 |
| Principal | 7 698 | 8 / 40 | 8 / 40 |
| Principal | 21 543 | 10 / 40 | 24 / 40 |
| Principal | 36 662 | 22 / 40 | 39 / 40 |
| Principal | 48 067 | 37 / 40 | 40 / 40 |

La première ligne vient d’un entraînement distinct. Les autres lignes suivent les poids successifs du même réseau. L’article utilise 100 jeux par configuration.

### Fausses découvertes et puissance avec knockoff+

Le réseau du tableau 10 a reçu 3 000 mises à jour. L’article indique 50 000 à 60 000 étapes. Les deux constructions de variables témoins sont testées sur les mêmes 480 jeux de données. La construction exacte utilise la covariance connue. La seconde l’estime.

La FDR est la moyenne des fractions de fausses découvertes, avec une fraction nulle pour les sélections vides. La puissance mesure la fraction des variables utiles retrouvées. Au seuil de 10 %, la règle knockoff+ impose au moins dix sélections dès qu’elle en fait une. Avec au plus huit variables utiles, toute sélection non vide contient donc des erreurs.

| Variables utiles | Construction | Cas | Seuil | FDR | Article | Puissance | Article |
|---|---|---:|---:|---:|---:|---:|---:|
| 5 à 8 | Exacte | 320 | 10 % | 0,0074 | 0,018 | 0,0105 | 0,04 |
| 5 à 8 | Exacte | 320 | 20 % | 0,1201 | 0,148 | 0,2141 | 0,49 |
| 5 à 8 | Estimée | 320 | 10 % | 0,0437 | 0,015 | 0,0564 | 0,03 |
| 5 à 8 | Estimée | 320 | 20 % | 0,2630 | 0,143 | 0,3692 | 0,48 |
| 20 | Exacte | 160 | 10 % | 0,0286 | 0,061 | 0,0772 | 0,47 |
| 20 | Exacte | 160 | 20 % | 0,1444 | 0,163 | 0,2612 | 0,64 |
| 20 | Estimée | 160 | 10 % | 0,0768 | 0,080 | 0,1441 | 0,51 |
| 20 | Estimée | 160 | 20 % | 0,2202 | 0,194 | 0,3478 | 0,66 |

### Les probabilités annoncées correspondent-elles aux fréquences observées ?

Les tableaux 8 et 17 regroupent les variables par probabilité prédite, en dix classes de même effectif à une unité près. L’erreur de calibration (ECE) est la moyenne pondérée des écarts absolus entre la probabilité annoncée et la fréquence observée. Le maximum indique le plus grand de ces écarts. Une ECE de 0,01 représente un point de pourcentage.

| Entraînement | Étapes | Cas | ECE | Maximum | AUPRC | Groupes à ±0,05 |
|---|---:|---:|---:|---:|---:|---:|
| Adapté · main-0 | 4 000 | 1 000 | 0,00366 | 0,01310 | 0,5468 | 10 / 10 |
| Adapté · main-0 | 4 000 | 10 000 | 0,00446 | 0,01916 | 0,5317 | 10 / 10 |
| Intermédiaire · main-0 | 36 662 | 10 000 | 0,00346 | 0,01691 | 0,6690 | 10 / 10 |

La dernière colonne compte les groupes définis par le nombre de lignes, le nombre de variables ou leur dépendance, où chaque classe a un écart inférieur ou égal à 0,05. L’article donne une ECE de 0,0005 et une AUPRC de 0,691 pour le modèle standard final. Ici, l’AUPRC classe ensemble les variables de tous les cas. Le tableau 1 calcule l’AUPRC pour chaque cas puis en prend la moyenne.

### Tests sur les données OpenML

Le tableau 12 utilise des données réelles avec une réponse simulée et des variables actives connues. Le tableau 13 conserve la réponse observée et ajoute des variables sans signal. Chaque extension conserve les poids du modèle adapté et tous les cas du test initial.

| Tableau | Modèle | Mesure | Nombre de cas | Test initial | Test complet | Article |
|---:|---|---|---:|---:|---:|---:|
| 12 | Standard | AUPRC | 280 → 1 400 | 0,3687 | 0,3727 | 0,517 |
| 12 | Standard | Part de fausses découvertes | 280 → 1 400 | 0,3489 | 0,3335 | 0,21 |
| 13 | Standard | Part de variables ajoutées | 70 → 350 | 0,0333 | 0,0267 | 0,116 |
| 13 | Standard | RMSE / TabPFN | 70 → 350 | 1,4339 | 1,3859 | 1,325 |

La RMSE est la racine de l’erreur quadratique moyenne. On calcule la moyenne géométrique des rapports entre la RMSE de SelectPFN et celle de TabPFN sur chaque cas. Au-dessus de 1, TabPFN prédit mieux. Les [mesures détaillées](verification/panels/extended_results.csv) séparent les cas initiaux des cas supplémentaires.

### Prédiction sur données simulées

Une valeur inférieure à 1 indique que SelectPFN prédit mieux que TabPFN en moyenne géométrique. Chaque rapport compare les racines des erreurs quadratiques moyennes (RMSE) sur les mêmes observations. SelectPFN utilise 64 tirages et TabPFN un ensemble de huit modèles.

| Modèle | Étapes | Cas | RMSE SelectPFN / TabPFN | Intervalle à 95 % |
|---|---:|---:|---:|---:|
| Standard adapté | 4 000 | 144 | 1,1930 | 1,1674 à 1,2217 |
| Lots d’origine | 7 698 | 144 | 1,0485 | 1,0352 à 1,0618 |
| Lots d’origine | 21 543 | 144 | 1,0035 | 0,9913 à 1,0149 |
| Lots d’origine | 36 662 | 144 | 0,9713 | 0,9591 à 0,9835 |
| Lots d’origine | 48 067 | 144 | 0,9590 | 0,9457 à 0,9718 |

Les [comparaisons appariées](verification/panels/tab_prediction_pairs.csv) couvrent 144 configurations. Chaque extension inclut les cas précédents. L’article utilise 50 répétitions par configuration. Les intervalles reposent sur 2 000 rééchantillonnages des jeux de données à poids fixes.

### Prédiction sur les six scénarios du tableau 19

La référence par moindres carrés connaît les variables actives. Nous avons refait ses 9 720 ajustements et vérifié les erreurs enregistrées. Les comparaisons utilisent les mêmes données d’entraînement et les mêmes 256 lignes de test par cas. Un rapport inférieur à 1 indique une erreur de prédiction plus faible pour SelectPFN.

| Modèle | Étapes | Répétitions | Cas | RMSE SelectPFN / référence | Intervalle à 95 % |
|---|---:|---:|---:|---:|---:|
| Standard adapté | 4 000 | 1 | 324 | 1,1490 | 1,1236 à 1,1765 |
| Standard adapté | 4 000 | 5 | 1 620 | 1,1493 | 1,1382 à 1,1610 |
| Lots d’origine | 7 698 | 1 | 324 | 0,9814 | 0,9584 à 1,0045 |
| Lots d’origine | 21 543 | 1 | 324 | 0,9315 | 0,9113 à 0,9525 |
| Lots d’origine | 36 662 | 1 | 324 | 0,9092 | 0,8878 à 0,9299 |
| Lots d’origine | 48 067 | 1 | 324 | 0,8994 | 0,8778 à 0,9203 |

Cette synthèse complémentaire présente la moyenne géométrique des rapports et un intervalle obtenu par 2 000 rééchantillonnages des cas appariés à poids fixes. Le [détail par scénario et nombre de lignes](verification/panels/support_prediction_pairs.csv) donne aussi les erreurs divisées par l’écart type du bruit, comme dans le tableau 19. L’article prévoit 30 répétitions par configuration.

### Processus gaussiens

Le tableau 7 compare les probabilités d’inclusion à une référence calculée par énumération. L’erreur absolue moyenne doit être faible et l’accord sur l’ensemble des variables doit être élevé.

| Modèle adapté | Erreur moyenne | Article | Accord | Article |
|---|---:|---:|---:|---:|
| 1 250 étapes | 0,3995 | 0,047 | 0,1840 | 0,780 |
| 5 000 étapes | 0,2306 | 0,037 | 0,4240 | 0,820 |
| Grand modèle · 4 000 étapes | 0,2518 | 0,028 | 0,3840 | 0,846 |

[Détail par durée d’entraînement](verification/panels/gp_schedules.csv). Les premiers tests utilisent 500 cas. Les extensions à 2 000 cas sont présentées séparément.

Les résultats suivants portent sur les 2 000 cas du protocole de test. La cible d’entraînement reste fixée à 16 000 cellules par mise à jour.

| Modèle | Étapes | Erreur moyenne | Accord | Accord si la référence sélectionne au moins une variable |
|---|---:|---:|---:|---:|
| Standard | 1 250 | 0,3981 | 0,1890 | 0,0000 |
| Standard | 5 000 | 0,2360 | 0,4115 | 0,3718 |
| Grand | 4 000 | 0,2567 | 0,3645 | 0,3231 |
| Standard | 25 000 | 0,1502 | 0,5885 | 0,5364 |

#### Tableau 7 · Calendrier complet avec des lots réduits

Les intervalles à 95 % portent sur les jeux de test. L’accord exige de retrouver exactement l’ensemble des variables dont la probabilité d’inclusion dépasse 0,5 dans la référence exacte. La mesure hors des cas proches du seuil garde les jeux où toutes les probabilités de référence s’écartent d’au moins 0,1 de ce seuil. La référence aléatoire redistribue les erreurs observées entre les variables et tire leurs signes au hasard.

| Étapes | Mesure | Jeux | Mesure et intervalle | Article |
|---:|---|---:|---:|---:|
| 25 000 | Erreur absolue des probabilités d’inclusion | 2 000 | 0,1502 [0,1438 à 0,1568] | 0,047 [0,046 à 0,049] |
| 25 000 | Accord sur l’ensemble de variables | 2 000 | 0,5885 [0,5670 à 0,6110] | 0,780 [0,762 à 0,799] |
| 25 000 | Accord hors des cas proches du seuil | 1 709 | 0,6793 [0,6571 à 0,7016] | 0,875 [0,860 à 0,891] |
| 25 000 | Accord de la référence aléatoire | 2 000 | 0,6955 [0,6755 à 0,7165] | 0,832 [0,816 à 0,848] |
| 25 000 | Surcroît de perte logarithmique | 2 000 | 0,1007 | 0,036 |

La [comparaison avec l’article](compare/index.html#gp) et le [rapport du tableau 7](gp-compact/index.html) utilisent la même référence exacte que les [comparaisons appariées entre calendriers](verification/panels/gp_schedule_pairs.csv). Les lots réduits limitent le volume d’entraînement à chaque étape.

## Dans quelle mesure les chiffres coïncident-ils ?

- Le protocole adapté fournit **566 des 848 estimations**. 31 respectent l’arrondi ou l’inégalité publiée. Sur les 553 estimations avec toutes les statistiques associées, 25 satisfont aussi ces comparaisons.
- À l’échelle d’origine, **15 des 231 estimations entièrement comparables** concordent avec toutes leurs statistiques associées. Ces résultats incluent des méthodes de référence. Les comptes des différents protocoles se recoupent.
- Les 848 estimations comptent les répétitions entre tableaux. Les effectifs sont suivis séparément. Un accord après arrondi ne prouve pas une identité des valeurs avant arrondi.
- Les [sources publiques](verification/public_material.json) consultées ne fournissent ni les poids de l’auteur ni la convention exacte de hachage des simulations. Le tirage des poids du réseau du scénario D reste inconnu. Le texte et le tableau 20 donnent deux bornes différentes pour la même comparaison avec LinearPFN, 0,054 et 0,053.

## Budget et reprise

Au relevé du 28/12/2026 à 12 h 57 UTC, Colab comptait 15 sessions libérées et une session en cours. La durée des connexions et leurs tarifs donnent une consommation estimée de **76,47 unités** sur les 150 autorisées. Après une réserve de 8 unités, le [budget disponible](verification/a100/allowance.json) est estimé à 65,53 unités.

1. Pour recalculer les résultats sans entraînement, ouvrez [le notebook CPU](../SelectPFN_Replay.ipynb) dans Colab avec le fichier **SelectPFN-records.zip** de la même version.
2. Pour reproduire le protocole adapté, utilisez [le notebook de budget](../SelectPFN_Budget.ipynb). Vérifiez le tarif et le temps restant avant toute utilisation payante.
3. Pour reprendre le modèle principal avec des lots plus petits, ouvrez [le notebook de reprise](colab/SelectPFN_Continue.ipynb). Les archives de poids sont indépendantes du ZIP de mesures.

## Couverture détaillée

| Modèle | Mises à jour vérifiées | Objectif adapté |
|---|---:|---:|
| main-0 | 4 000 | 4 000 |
| main-1 | 4 000 | 4 000 |
| main-2 | 4 000 | 4 000 |
| large | 4 500 | 6 000 |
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
