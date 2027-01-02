# SelectPFN · Pourquoi utiliser Colab et le Mac ?

[Pourquoi les résultats diffèrent-ils de l’article ?](ECARTS.md)

**Le modèle standard de graine 0 a terminé les 80 000 mises à jour et ses neuf séries d’évaluation.** Ses poids servent à réexaminer plusieurs questions de l’article. Pour chaque comparaison, le nombre de cas testés et les choix de simulation déterminent ce qu’on peut en conclure. Le grand réseau, les autres graines et les modèles spécialisés demandent leurs propres entraînements.

Ce guide explique les choix de calcul au 28 décembre 2026. Les [compteurs vérifiés](CHECKPOINT.md), le [bilan des résultats](output/BILAN.md) et les [écarts avec les tableaux du papier](output/compare/index.html) permettent de suivre les mises à jour.

## Que comptent les 50 990 évaluations ?

Une simulation peut servir à mesurer le classement, la sélection exacte et la prédiction. Le tableau compte une évaluation par usage dans une série. La troisième colonne indique combien de jeux apparaissent pour la première fois en lisant les lignes de haut en bas.

| Série du standard | Évaluations | Nouveaux jeux avec empreinte | Nouveaux tests de prédiction |
|---|---:|---:|---:|
| Classement principal | 7 200 | 7 200 | — |
| Classement avec 20 variables | 2 400 | 2 400 | — |
| Sélection exacte sur six scénarios | 9 720 | 5 400 | — |
| Détection des interactions | 3 000 | 2 740 | — |
| Calibration des probabilités | 10 000 | Comptés séparément | — |
| OpenML avec réponse simulée | 1 400 | 1 400 | — |
| OpenML avec réponse observée | 350 | 350 | 350 |
| Prédiction sur la grille principale | 7 200 | 0 | 7 200 |
| Prédiction sur les six scénarios | 9 720 | 0 | 5 400 |
| **Total** | **50 990** | **19 490** | **12 950** |

Les 10 000 tâches de calibration portent des identifiants distincts et ne disposent pas des mêmes empreintes. Elles restent donc à part. Les 12 950 tests de prédiction se rapportent aux jeux déjà comptés dans la troisième colonne. En particulier, les tableaux 9 et 19 partagent 4 320 tests. Les erreurs enregistrées y sont identiques pour chaque méthode commune.

Le [contrôle des recoupements](output/verification/standard_overlap.csv) vérifie que les entrées, les probabilités de sélection et les décisions concordent sur chaque jeu partagé. Sur les cas de prédiction communs, il vérifie aussi les empreintes des lignes de test et les erreurs. On peut le relancer depuis le dossier du projet avec `python -m scripts.standard_overlap chemin/vers/SelectPFN-records.zip`.

## Une étape, un entraînement et une évaluation

Imaginons un tableau de 100 lignes et 50 variables, dont cinq influencent la réponse. Le simulateur connaît ces cinq variables. Le réseau doit apprendre à les repérer et à prédire la réponse sur de nouvelles lignes. Une étape rassemble plusieurs tableaux simulés, combine les erreurs sur ces deux objectifs et met à jour une fois les paramètres du réseau.

Sur cet exemple de 5 000 cellules par tableau, une cible de 350 000 correspond à 70 tableaux par étape, contre environ 3 avec une cible de 16 000. Le nombre varie selon les dimensions simulées. Quand un seul tableau dépasse la cible, il est conservé entier.

Après l’entraînement, on fige les poids. Pour chaque nouveau tableau, le réseau produit une probabilité d’inclusion par variable. On retient les probabilités **strictement supérieures à 0,5**. On peut aussi tirer 64 ensembles de variables suivant ces probabilités et moyenner les prédictions. Ces opérations d’évaluation n’ajoutent aucune étape d’entraînement.

## Quels calculs ont un lien direct avec le résultat publié ?

| Opération | Apport à la reproduction |
|---|---|
| Entraîner le modèle standard de graine 0 sur Colab | Effectuer 80 000 mises à jour avec des lots de taille comparable à celle du papier. À chaque changement de session, restaurer les poids, l’optimiseur et les compteurs. |
| Tester les poids Colab sur le Mac | Mesurer les performances du modèle Colab sans modifier ses poids. L’appareil de test peut modifier légèrement les arrondis numériques. |
| Calculer les méthodes de comparaison et les références exactes | Réutiliser ces mesures pour les modèles qui ont les mêmes jeux de test. Par exemple, la référence de moindres carrés du tableau 19 est indépendante du réseau. |
| Entraîner de petites versions sur le Mac | Vérifier le déroulement des expériences, explorer la sensibilité à un entraînement réduit et couvrir les variantes qui coûteraient trop cher à leur taille initiale. Ces poids restent séparés de ceux de Colab. |
| Ajouter des jeux de test aux versions réduites | Réduire l’incertitude de la mesure pour ces poids. Cela ne corrige pas le manque d’entraînement du réseau. |

Le Mac consomme de l’électricité, de la mémoire, du temps processeur et du temps GPU. Il n’utilise aucune unité Colab. En cas de concurrence pour les ressources locales, les tests des poids entraînés à l’échelle du papier et les méthodes de comparaison sont prioritaires.

## Les entraînements reconstruits

Le standard utilise 6 couches de largeur 128 et 4 têtes d’attention. Le grand réseau utilise 8 couches de largeur 256 et 8 têtes. La taille du réseau est conservée dans les versions réduites. La graine détermine notamment l’initialisation et les simulations. Changer de graine donne un autre entraînement.

| Famille | Nombre de réseaux | Étapes de référence pour chacun | Étapes réduites pour chacun |
|---|---:|---:|---:|
| Standard, graines 0, 1, 2 | 3 | 80 000 | 4 000 |
| Grand réseau | 1 | 120 000 | 6 000 |
| Mélange modifié sans la famille d’interactions pures | 1 | 80 000 par hypothèse | 4 000 |
| Fréquence des interactions pures | 9 | 40 000 | 2 000 |
| Sélection avec variables témoins, dite knockoff+ | 1 | 50 000 à 60 000 | 3 000 |
| Processus gaussiens, réseau standard | 1 | 25 000 puis 75 000 de plus | 1 250 puis 3 750 de plus |
| Processus gaussiens, grand réseau | 1 | 80 000 | 4 000 |

Le [plan de référence](output/budget/training.csv) retient 350 000 cellules dans la plage de 300 000 à 400 000 de l’annexe et 60 000 étapes pour knockoff+. Il représente **1 040 000 mises à jour** selon ces choix. Les 17 versions réduites totalisent 52 000 mises à jour avec une cible de 16 000 cellules chacune. Pour le standard de graine 0, les simulations planifiées représentent 110 467 899 cellules contre 27 999 116 703, soit **0,395 %** du volume de référence. Le coût en secondes dépend aussi de la forme des tableaux et du matériel.

Les [17 modèles adaptés](output/verification/models-budget.json) ont atteint leur objectif de 52 000 mises à jour au total. Leurs journaux comptent 346 651 tâches simulées et 1 377 802 804 cellules, selon les compteurs propres à chaque expérience. Le [contrôle de restauration](output/verification/resume-budget.json) couvre les 17 états sauvegardés. Les tests de performance suivent un calendrier séparé.

Une série supplémentaire sur les processus gaussiens conserve les 100 000 étapes avec des lots de 16 000 cellules pour examiner l’effet d’un calendrier plus long. Les deux jalons d’un même réseau ne comptent qu’une fois dans les entraînements. Les essais de vitesse sur GPU, les anciens essais avec des dimensions plafonnées et la branche à petits lots issue de l’étape 48 067 restent aussi distincts.

## Tableaux 1 à 3 et 15 · Quel gain mesure-t-on avec le grand réseau ?

Sur les **7 200 mêmes simulations**, le grand réseau adapté obtient une AUPRC supérieure de **0,0329** à celle du standard adapté, avec un intervalle apparié à 95 % de 0,0314 à 0,0344. Le papier rapporte un gain de **0,017** [0,016 à 0,018]. Les deux comparaisons favorisent le grand réseau. La taille des réseaux et leur durée d’entraînement changent ensemble, ce qui empêche d’isoler l’effet de la taille.

| Mesure | Jeux | Standard adapté à 4 000 étapes | Grand adapté à 6 000 étapes | Standard de l’article | Grand de l’article |
|---|---:|---:|---:|---:|---:|
| AUPRC du tableau 1 | 7 200 | 0,6123 | 0,6452 | 0,754 | 0,771 |
| Ensemble exactement retrouvé au tableau 1 | 7 200 | 0,83 % | 2,86 % | 19,2 % | 21,5 % |
| AUPRC à 20 variables du tableau 3 | 2 400 | 0,8323 | 0,8592 | 0,916 | 0,923 |

Les [résultats sur la grille complète](output/extended/comparison.csv) conservent les 720 et 240 premiers jeux de la [comparaison initiale](output/budget/report/comparison.csv). La première ligne évalue la qualité du classement des variables. La deuxième exige de retrouver toutes les variables utiles sans en ajouter aucune. Le standard entraîné **80 000 étapes sur Colab** atteint pour sa part 0,7975 et 24,47 % sur les 7 200 jeux. Pour comparer les deux architectures dans les conditions de l’article, il reste à entraîner le grand réseau pendant 120 000 étapes avec les lots d’origine.

## Tableaux 4 et 18 · Quelles variables sont retrouvées ensemble ?

Un essai est réussi si les variables dont la probabilité d’inclusion dépasse 0,5 correspondent exactement aux variables utilisées pour simuler la réponse. Sur les **9 720 jeux** du tableau 18, le [standard à 80 000 étapes](output/verification/panels/standard_support.csv) réussit 4 177 fois (42,97 %). Le [grand réseau à 6 000 étapes](output/extended/comparison.csv) réussit 1 002 fois (10,31 %), le standard à 4 000 étapes 658 fois (6,77 %). Parmi les deux modèles adaptés, le grand réussit seul dans 487 cas, le standard seul dans 143.

Le tableau 4 détaille six groupes de 540 jeux chacun. Les trois colonnes centrales donnent le nombre de sélections entièrement correctes. Les taux de l’article sont arrondis.

| Scénario et nombre de lignes | Standard à 80 000 | Standard à 4 000 | Grand à 6 000 | Article, standard à 80 000 | Article, grand à 120 000 |
|---|---:|---:|---:|---:|---:|
| C · 300 | 62 | 0 | 0 | 7 % | 15 % |
| C · 800 | 167 | 0 | 0 | 24 % | 41 % |
| D · 300 | 170 | 1 | 9 | 2 % | 4 % |
| D · 800 | 333 | 6 | 61 | 23 % | 36 % |
| L10 · 300 | 157 | 0 | 7 | 28 % | 33 % |
| L10 · 800 | 283 | 2 | 45 | 53 % | 59 % |

Un zéro dans ce tableau peut masquer des détections partielles. Dans le groupe C à 800 lignes, le grand réseau adapté retrouve les deux variables du terme sinusoïdal sur 4 jeux et une seule sur 33 autres. Il ne retrouve jamais exactement les six variables utiles sans en ajouter. Le standard à 80 000 étapes retrouve le couple sur 191 jeux et l’ensemble exact sur 167. Le tableau 6 étudie ce couple sur une grille différente.

## Tableaux 15 et 20 · Quelles différences restent significatives ?

Le standard à 80 000 étapes a une AUPRC moyenne supérieure à celles des douze méthodes comparées sur les mêmes 7 200 jeux et des trois méthodes comparées sur les mêmes 2 400 jeux. Les corrections de Holm portent sur des groupes plus larges de 27 et 8 tests, dont certains nécessitent le grand réseau au calendrier d’origine.

On peut [borner les valeurs corrigées](output/verification/holm-80000/README.md) en laissant les résultats encore inconnus prendre toutes les valeurs possibles. Sur 15 tests du standard, 13 doivent donner la même mention `<1e-300` que l’article. Pour LinearPFN et DART à 20 variables, même la borne supérieure est inférieure à la valeur publiée. Les deux tests qui comparent le standard à TabPFN par permutation ou SHAP restent à compléter. Le décompte des résultats reproduits exclut ces bornes.

### Que donnent les comparaisons partielles avec les classements de TabPFN ?

Le tableau 9 évalue les prédictions. Aux tableaux 15 et 20, on demande à TabPFN de classer les variables. Pour la permutation, on mesure la hausse de l’erreur quand on mélange les valeurs d’une colonne. Pour SHAP, on estime la contribution de chaque variable aux prédictions. On soustrait ensuite l’AUPRC de ce classement à celle de SelectPFN pour chaque jeu de données. Le [fichier des différences appariées](output/verification/panels/importance_pairs.csv) détaille les quatre scénarios.

| Méthode de classement | Jeux utilisés / article | Composantes de TabPFN | Écart à 4 000 étapes | Écart à 80 000 étapes et IC à 95 % | Écart du papier |
|---|---:|---:|---:|---:|---:|
| Permutation | 144 / 1 440 | 1 sur 8 | −0,0163 | +0,1696 [0,1409 à 0,1978] | +0,147 |
| SHAP | 48 / 960 | 8 sur 8 | −0,0595 | +0,0387 [0,0196 à 0,0590] | +0,090 |

Le modèle final fait mieux dans 111 cas sur 144 pour la permutation et 28 sur 48 pour SHAP. Il fait jeu égal dans 28 et 16 cas respectivement. Chaque test couvre une seule répétition de toutes les configurations. Les intervalles reposent sur 2 000 rééchantillonnages des paires et ne mesurent pas l’effet de passer d’une à huit composantes. Ces estimations restent séparées des corrections de Holm du papier.

### Quel est l’effet du passage d’une à huit composantes ?

Pour les **48 configurations à 50 variables** du tableau 15, la [comparaison avec huit composantes](output/verification/panels/permutation_ensemble.csv) reprend exactement les jeux de la première répétition, le découpage des observations et les permutations. TabPFN passe d’une AUPRC de 0,7457 à 0,7781. Le gain apparié vaut **0,0324** [0,0066 à 0,0611].

Le standard entraîné à 80 000 étapes atteint 0,8935 sur ces mêmes jeux, soit un avantage de **0,1154** [0,0760 à 0,1595] sur TabPFN à huit composantes. Il gagne dans 31 cas, fait jeu égal dans 14 et perd dans 3. L’estimation de 0,147 dans le papier réunit aussi les essais à 200 et 500 variables, avec dix répétitions par configuration.

## Tableaux 1 et 16 · Pourquoi regarder le scénario D séparément ?

Dans le scénario D, un réseau fixé avant la simulation transforme huit variables en signal. Ses poids font partie du générateur des données, indépendamment des poids que SelectPFN apprend ensuite à l’entraînement. Les poids utilisés par l’auteur pour D manquent dans les sources publiques.

Au [terme des 80 000 mises à jour](output/verification/main-80000/README.md), les 7 200 jeux donnent une AUPRC de **0,7975** [0,7921 à 0,8028] contre **0,754** [0,748 à 0,759] dans le tableau 1. Les scénarios A, B et C donnent 0,7933 ensemble. Le scénario D donne 0,8100. Sur l’écart de 0,0439 calculé à partir de la figure 1, D contribue pour environ **0,0331**. Le calcul à partir des chiffres arrondis des tableaux place cette contribution entre 0,0312 et 0,0337.

Au jalon intermédiaire de 48 067 étapes, les 5 400 cas des scénarios A, B et C donnent ensemble une AUPRC de **0,7799**, proche des **0,7790** lus sur la figure 1. Les 1 800 cas du scénario D donnent **0,7982** contre environ **0,6774**. Comme chaque scénario pèse un quart, D contribue pour environ **0,0302** à l’écart global de **0,0309**. Le [calcul par scénario et par étape](output/verification/panels/main_designs.csv) sépare les lectures graphiques des bornes déduites des arrondis du papier.

Pour tester l’influence de ce choix, on évalue les mêmes poids de SelectPFN avec **65 réseaux générateurs**. Dans l’étude principale, chaque générateur sert à produire les réponses de 72 jeux, à variables et bruit standardisé identiques. À 36 662 étapes, l’AUPRC vaut 0,7946 avec le générateur initial et 0,6886 en moyenne pour les 64 autres. Deux tirages sur 64 dépassent le premier. Le [diagnostic de sensibilité](output/verification/panels/design_D_sensitivity.csv) suit ce protocole séparément pour chaque jalon étudié. La comparaison principale garde le générateur de départ et les quatre scénarios.

Avec les [poids finaux](output/verification/panels/design_D_paired.csv), le générateur initial donne une AUPRC de **0,8071** sur les mêmes 72 cas D, contre une moyenne de **0,7017** sur les 64 autres tirages. Deux tirages sur 64 le dépassent. En gardant aussi les 216 cas A, B et C des deux premières répétitions, l’AUPRC sur les quatre scénarios passe de 0,8028 avec le tirage initial à 0,7765 en moyenne sur les autres. Pour chacun de ces 64 tirages, le score global augmente entre les étapes 36 662 et 80 000. On retrouve donc l’effet de la poursuite de l’entraînement sur ce sous-ensemble, malgré la sensibilité du niveau du score au générateur.

### Que devient la sélection exacte quand le générateur change ?

À 800 observations, le modèle final retrouve toutes les variables actives sans faux positif dans **333 jeux D sur 540** (61,7 %). L’article donne 23 %. Pour tester le rôle du générateur sur cette mesure, on reprend les deux premières répétitions de chacune des 18 configurations, soit 36 jeux. Le réseau de réponse change à chaque tirage, en gardant les variables explicatives et le bruit standardisé de chaque jeu.

Avec le générateur initial, on compte 12 succès sur 18 à chacune des deux répétitions, soit **24 sur 36**. Les 64 autres générateurs donnent en moyenne **9,5 succès sur 36** (26,4 %), avec une étendue de 0 à 25. Trois tirages sur 64 atteignent ou dépassent les 24 succès initiaux. Les [résultats pour 100, 300 et 800 observations](output/verification/panels/design_D_recovery.csv) donnent les effectifs pour chaque tirage. Les 64 tirages réutilisent les mêmes 36 jeux par taille. La proximité entre leur moyenne et les 23 % de l’article ne permet pas de retrouver les poids utilisés par l’auteur.

### La précision de calcul peut-elle expliquer l’écart ?

On a réévalué les mêmes poids finaux sur les mêmes données en précision simple (FP32) et en précision réduite (BF16) sur le GPU Apple. Ce test isole le calcul des prédictions une fois l’entraînement terminé. Il ne mesure pas l’effet qu’aurait un nouvel entraînement en FP32.

| Première répétition de chaque configuration | AUPRC FP32 | AUPRC BF16 | Décisions de sélection différentes |
|---|---:|---:|---:|
| 144 cas de l’étude principale | 0,810758 | 0,810700 | 14 / 36 000 |
| 48 cas à 20 variables | 0,926585 | 0,926569 | 1 / 960 |

Les [probabilités BF16](output/verification/precision/main-0-80000-mlx/summary.csv) correspondent exactement à celles du calcul initial pour ces 192 jeux. Sur les 48 petits jeux, la [comparaison FP32 entre le CPU et le GPU](output/verification/precision/main-0-80000-mlx/cpu.json) donne les mêmes 960 décisions. La différence moyenne d’AUPRC associée à la précision d’inférence est faible sur cet échantillon. La [manière de calculer l’aire sous la courbe](output/verification/precision/main-0-80000-mlx/integration.csv) a un effet plus visible. Sur les 144 cas, l’interpolation linéaire en BF16 donne 0,804942, contre 0,810700 avec la précision moyenne retenue pour toutes les comparaisons.

## Tableau 6 · Effet de la fréquence des interactions

Le [standard à 80 000 étapes](output/verification/sweep-80000/README.md) fournit la ligne de référence de notre reproduction. Sur 100 jeux de 800 observations avec un rapport signal sur bruit de 5, il sélectionne les deux variables du terme sinusoïdal sur 94 jeux, une seule sur trois jeux et aucune sur trois jeux. Cela donne (2 × 94 + 3) / 200, soit 95,5 % de détections individuelles, contre 97 % dans l’article. Sur les 100 jeux à 1 000 observations avec un rapport signal sur bruit de 20, les deux variables sont toujours retrouvées.

Les deux configurations ci-dessus ont un signal fort. Pour le seuil de détection, on ajuste une courbe aux 30 configurations. Le seuil correspond au niveau d’information auquel une variable du couple a une chance sur deux d’être retenue. Il vaut **197,6 contre 249** dans l’article. La différence de graduation de l’axe explique peu cet écart. Avec le coefficient moyen déduit des [abscisses de la figure 3](reference/figure3_counts.csv), le seuil passerait à 198,3. L’estimation principale conserve le coefficient théorique.

Dans le simulateur d’entraînement, une famille de tâches demande de reconnaître des variables qui n’agissent que par leur interaction. Le paramètre ω donne le poids de cette famille dans le mélange. Les neuf variantes entraînées en 2 000 étapes chacune n’ont sélectionné ni x₃ ni x₄ dans les deux configurations phares du tableau, même après extension à 100 répétitions par configuration. Cela motive une nouvelle série à 40 000 étapes, avec la même cible réduite de 16 000 cellules. Les deux calendriers restent distincts.

Les [effectifs par paire et par configuration](output/extended/omega_sweep_counts.csv) permettent de recalculer les deux seuils de détection. Pour les neuf réseaux à 2 000 étapes, la courbe de détection de x₃ et x₄ reste sous 50 % sur la grille. Pour x₁ et x₂, trois réseaux atteignent ce niveau. À ω = 30 %, les deux graines donnent des seuils de 148,9 et 3 758,3 contre moins de 56 pour les deux dans l’article. Avec aussi peu d’étapes, une seule graine donne donc une indication fragile de l’effet de cette pondération.

L’ordre est fixé avant de lire les résultats de cette nouvelle série. Pour la graine 0, on commence par 0 % et 30 % afin de comparer les extrêmes, puis on ajoute 12 %, 3 % et 1 %. Pour la graine 1, l’ordre prévu est 30 %, 12 %, 3 % puis 1 %. Chaque entraînement repart d’une initialisation indépendante des poids des autres réseaux. À graine fixée, les poids initiaux sont identiques. La limite de calcul peut laisser des modèles inachevés.

Le [plan de simulation](output/verification/omega_plan.csv) donne le volume prévu **par réseau** à 40 000 mises à jour. Pour chaque graine et à chaque étape, les deux calendriers tirent les mêmes nombres de lignes et de colonnes. La cible du lot détermine combien de jeux on simule avec ces dimensions. Les nombres de référence ci-dessous viennent de notre simulateur, car l’auteur ne publie pas ses journaux par étape.

| Graine | Jeux à 16 000 cellules | Jeux à 350 000 cellules | Cellules simulées à 16 000 | Part du volume de référence |
|---|---:|---:|---:|---:|
| 0 | 241 294 | 5 164 533 | 1 073 835 634 | 7,67 % |
| 1 | 238 793 | 5 105 154 | 1 092 233 687 | 7,80 % |

Le ratio des cibles, 16 000 / 350 000, vaut 4,57 %. Le volume réel prévu est plus élevé car chaque lot contient au moins un tableau entier. Avec la graine 0, le tableau dépasse à lui seul 16 000 cellules à 10 737 étapes. Le [détail par phase](output/verification/omega_phases.csv) montre cet effet quand le maximum de variables passe de 50 à 200 puis à 500. Ces volumes ne prédisent ni le temps de calcul ni les unités facturées.

Le réglage ω = 0 conserve les proportions relatives des six autres familles en redistribuant entre elles le poids des interactions. L’ablation du tableau 1 change aussi leurs proportions et la manière de simuler certains effets. Ce sont deux expériences distinctes.

Chaque réseau terminé doit être testé sur les mêmes 3 000 jeux de données, soit 30 configurations et 100 répétitions par configuration. Les comparaisons portent sur le classement des variables par AUPRC, les deux seuils de détection à 50 % et la proportion de x₃ et x₄ retenues pour les couples (800, 5) et (1 000, 20) de taille d’échantillon et de rapport signal sur bruit. Pour ces dernières mesures, on compte séparément les cas où aucune, une ou les deux variables dépassent 0,5. Les empreintes des données et les indices actifs doivent coïncider avant la comparaison.

Conserver 40 000 étapes permet de tester le rôle de la durée d’entraînement. La diminution de la taille des lots réduit le nombre de tâches simulées. Les différences observées avec l’article pourront aussi refléter les choix du simulateur et de la précision numérique.

## Tableau 7 · Jusqu’où les petits lots reproduisent-ils la sélection de référence ?

Le simulateur de cette expérience utilise des processus gaussiens avec peu de variables. On peut donc calculer la probabilité d’inclusion exacte de chaque variable en énumérant les ensembles possibles. Le réseau prédit ces probabilités en une passe. L’accord demande de retrouver **tout l’ensemble** des variables sélectionnées au seuil de 0,5.

Le papier donne deux résultats pour le réseau standard. L’accord atteint **78,0 % à 25 000 étapes** et **82,0 % à 100 000 étapes**. La valeur de 84,6 % concerne une autre architecture, le grand réseau entraîné pendant 80 000 étapes.

Nos [mesures à 25 000 étapes](output/compare/index.html#gp) utilisent 261 959 tableaux d’entraînement et les 2 000 cas de test. L’accord atteint **58,85 %** avec un intervalle à 95 % de 56,70 % à 61,10 %. L’écart avec l’article au même stade est de 19,15 points. Le modèle à 1 250 étapes ne sélectionne jamais de variable et obtient 18,9 % d’accord. Sur les 2 000 mêmes jeux, le [gain mesuré entre ces deux entraînements](output/verification/panels/gp_schedule_pairs.csv) est de 39,95 points, avec un intervalle à 95 % de 37,55 à 42,50 points. Cet intervalle mesure l’incertitude liée aux jeux de test. Il ne tient pas compte des variations entre entraînements.

À 25 000 étapes, le réseau retrouve exactement l’ensemble de référence sur 1 177 jeux. Parmi les 823 désaccords, [515 comportent uniquement des oublis, 213 uniquement des ajouts et 95 les deux](output/verification/panels/gp_schedules.csv). La comparaison porte sur les variables retenues par énumération au seuil de 0,5. Les variables utilisées pour simuler le jeu peuvent être différentes.

Le surcroît de perte logarithmique par rapport à la prédiction exacte vaut 0,1007 à 25 000 étapes, contre 0,036 dans le papier. La [décomposition sur les 2 000 mêmes jeux](output/verification/panels/mixture_compact_25k.csv) remplace successivement quatre parties du calcul exact.

| Modification successive | Variation moyenne de la perte |
|---|---:|
| Tirer chaque variable indépendamment avec sa probabilité d’inclusion exacte | +0,00019 |
| Utiliser les probabilités d’inclusion du réseau | +0,03728 |
| Remplacer la moyenne exacte du mélange par 64 tirages | +0,00093 |
| Remplacer les prédictions conditionnelles exactes par celles du réseau | +0,06233 |

Ce diagnostic dépend de l’ordre des remplacements. Il indique que, sur ce modèle, les erreurs des probabilités d’inclusion et des prédictions conditionnelles contribuent le plus à l’écart. La [comparaison des deux calendriers](output/verification/panels/gp_schedule_pairs.csv) conserve les mêmes cas et mesure l’incertitude par rééchantillonnage apparié.

## Tableaux 8 et 17 · Peut-on se fier aux probabilités annoncées ?

Une variable reçoit une probabilité d’être active. On trie les probabilités des 10 000 simulations, puis on les répartit en dix classes d’effectif presque égal. Dans chaque classe, on compare la probabilité moyenne à la proportion réelle de variables actives. L’ECE résume les écarts absolus en les pondérant par le nombre de variables.

| Modèle standard à 80 000 étapes | Article | Reproduction |
|---|---:|---:|
| Erreur moyenne pondérée | 0,0005 | 0,000673 |
| Plus grand écart entre les dix classes | 0,0034 | 0,002788 |
| AUPRC sur toutes les variables réunies | 0,691 | 0,686950 |
| Groupes observables dans la tolérance de 0,05 | 10 / 10 | 10 / 10 |

Cette tolérance est respectée dans chacun des [dix groupes observables](output/verification/panels/final_calibration_strata.csv), même si les variables de même score changent d’ordre aux frontières des classes. Le [contrôle des ex æquo](output/verification/panels/final_calibration_ties.csv) donne un écart maximal possible de 0,003204 sur l’ensemble et de 0,015827 sur le groupe le plus sensible.

Les [seize autres lignes du tableau 17](output/verification/panels/final_calibration_latent.csv) utilisent des informations connues du simulateur. Sur les 364 jeux sans signal, l’écart maximal atteint 0,1512 contre 0,183 dans l’article. Les lignes de signal nul, de famille nulle et de support vide décrivent les mêmes jeux.

Les points de la [figure 4](output/verification/panels/final_reliability.csv) regroupent les variables par intervalles de largeur 0,1. On y reconstitue 1 060 307 variables, dont 46 517 actives. Le nouveau tirage en contient 1 083 752, dont 45 447 actives. Le nombre identique de jeux simulés laisse donc subsister un écart de composition. La moyenne du tableau 1, calculée jeu par jeu, répond à une autre question.

## Tableau 9 · Comment comparer les erreurs de prédiction ?

Le modèle à 80 000 étapes et TabPFN à huit composantes sont évalués sur les mêmes données. Le tableau montre comment évolue la comparaison lorsqu’on ajoute des répétitions dans chacune des 144 configurations. Les jeux de chaque ligne sont inclus dans la suivante. Les estimations sont donc liées.

| Répétitions | Jeux communs | RMSE de SelectPFN / TabPFN et IC à 95 % | Configurations favorables à SelectPFN | Rapport maximal |
|---:|---:|---:|---:|---:|
| 1 | 144 | 0,9468 [0,9328 à 0,9593] | 107 / 144 | 1,0596 |
| 5 | 720 | 0,9515 [0,9418 à 0,9606] | 123 / 144 | 1,0353 |
| 10 | 1 440 | 0,9498 [0,9397 à 0,9588] | 128 / 144 | 1,0290 |
| 15 | 2 160 | 0,9509 [0,9412 à 0,9596] | 126 / 144 | 1,0347 |

L’article donne 0,946 [0,936 à 0,955] et un maximum de 1,039 sur 7 200 jeux. Le [détail par configuration](output/verification/panels/table9_settings.csv) permet de retrouver les [résultats par nombre de répétitions](output/verification/panels/table9_estimates.csv).

Pour comparer les entraînements entre eux, la [comparaison directe](output/verification/panels/prediction_training.csv) utilise les mêmes données pour les trois réseaux. Le dénominateur de chaque rapport est alors l’erreur d’un autre réseau SelectPFN. Ces calculs peuvent couvrir davantage de jeux car ils ne dépendent pas de la progression de TabPFN.

Le papier compare SelectPFN et TabPFN dans 144 configurations. Une configuration fixe le scénario, le nombre de lignes, le nombre de variables, la corrélation et le rapport signal sur bruit. Pour chaque configuration, on calcule séparément la moyenne des erreurs de chaque méthode sur les répétitions. On divise la moyenne de SelectPFN par celle de TabPFN. La moyenne géométrique de ces **144 rapports** et son intervalle à 95 % se calculent sur les configurations. Un rapport inférieur à 1 favorise SelectPFN.

Le calcul utilise les mêmes données d’entraînement et de test pour les deux méthodes. À chaque répétition complète correspondent 144 nouvelles paires. Le papier en utilise 50 par configuration, soit 7 200 paires. Les comparaisons intermédiaires gardent les 144 configurations et réduisent les répétitions. Le maximum et le nombre de rapports supérieurs à 1,05 sont particulièrement sensibles à cette réduction.

Le [diagnostic par jeu de données](output/verification/panels/tab_prediction_pairs.csv) fait directement la moyenne géométrique des rapports individuels. Avec une seule répétition, les deux estimations centrales coïncident. Dès qu’on dispose de plusieurs répétitions, le rapport des moyennes et la moyenne des rapports peuvent diverger. La comparaison avec le tableau 9 utilise le premier calcul.

Les [résultats par réseau et par nombre de répétitions](output/verification/panels/table9_estimates.csv) gardent uniquement les jeux communs à SelectPFN et TabPFN. Pour chaque paire, on vérifie que les données d’entraînement et de test sont identiques. Les premiers jeux restent présents dans chaque extension. On peut aussi calculer deux indicateurs sur tous les jeux terminés par SelectPFN seul. Le premier compare l’erreur avec les variables sélectionnées au seuil de 0,5 à celle du même réseau avec les vraies variables. Le second, le score CRPS, mesure la qualité de la distribution prédite sur 64 tirages de sous-ensembles.

Le [contrôle des simulations régénérées](output/verification/prediction_identity.json) couvre les 7 200 jeux du standard adapté, soit 1 843 200 lignes de test. Pour chaque jeu, la sélection et la prédiction utilisent les mêmes probabilités d’inclusion. Les 1 800 000 valeurs ont été comparées une à une. Cette vérification porte sur nos données et nos graines. Les empreintes des simulations de l’auteur restent inconnues.

Sur les [144 premiers jeux](output/verification/prediction-144/table9_settings.csv), au jalon de 48 067 étapes, le [rapport global](output/verification/prediction-144/table9_estimates.csv) atteint 0,9590, avec un intervalle à 95 % de 0,9452 à 0,9707. Sept configurations sur 144 dépassent 1,05, avec un maximum de 1,0943. Le papier rapporte 0,946, zéro dépassement et un maximum de 1,039 après 80 000 étapes et 50 répétitions. Le bilan distingue ce jalon des évaluations à 80 000 étapes et indique le nombre de répétitions terminées.

## Tableaux 12 et 13 · Que nous apprennent les quatre jeux OpenML ?

Le tableau 12 garde les corrélations entre les variables de quatre jeux réels et simule la réponse à partir de variables choisies à l’avance. On connaît donc la bonne sélection pour chacun des 1 400 jeux. On peut mesurer la qualité du classement et la proportion de fausses découvertes.

Les [résultats du modèle standard](output/verification/openml-80000/README.md) donnent une AUPRC de 0,5658 contre 0,517 dans le tableau 12 et une part de fausses découvertes de 24,35 % contre 21 %. Sur les mêmes 1 400 jeux, le passage de 36 662 à 80 000 étapes augmente l’AUPRC de 0,0238 [0,0203 à 0,0273] et réduit la part de fausses découvertes de 2,58 points.

Le tableau 13 garde aussi les réponses réelles. On ajoute des copies de colonnes dont les lignes ont été permutées. On peut compter les copies retenues, mais on ignore quelles variables d’origine sont réellement utiles. Une sélection vide donne une part de copies égale à zéro. Un modèle très prudent peut donc afficher un bon résultat sur ce critère et manquer des variables utiles.

Chaque évaluation ci-dessous porte sur 350 découpages. Les quatre premières lignes réutilisent les mêmes découpages reconstruits.

| Modèle | Étapes | Sélections vides | Part moyenne des copies retenues dans la sélection | RMSE / TabPFN |
|---|---:|---:|---:|---:|
| Standard adapté, graine 0 | 4 000 | 119 / 350 | 2,67 % | 1,3859 |
| Grand réseau adapté | 6 000 | 112 / 350 | 2,93 % | 1,3421 |
| Standard intermédiaire | 36 662 | 86 / 350 | 3,50 % | 1,2411 |
| Standard final | 80 000 | 48 / 350 | 9,12 % | 1,2270 |
| Standard de l’article | 80 000 | — | 11,6 % | 1,325 |
| Grand réseau de l’article | 120 000 | — | 11,0 % | 1,299 |

Le rapport de 1,2270 [1,1825 à 1,2738] correspond à une erreur de prédiction supérieure de 22,70 % à celle de TabPFN en moyenne géométrique. Le standard final obtient une erreur plus faible que TabPFN sur 66 découpages. Son rapport d’erreur est de 2,8164 sur Tecator et de 1,0065 sur Topo 2.1. Le calcul conserve les quatre sources. La sélection à 0,5 et la prédiction moyenne sur 64 tirages répondent à deux questions différentes.

Le [contrôle des observations de test](scripts/response_identity.py) compare les empreintes des données d’apprentissage et de test avant de former les rapports d’erreur. Parmi les 350 résultats de TabPFN, 232 avaient déjà les deux empreintes. Les 118 autres ont été recalculés à huit composantes. Les erreurs sont identiques aux valeurs sauvegardées. Ces vérifications n’ajoutent aucun cas aux effectifs annoncés.

## Comment le modèle standard a-t-il été entraîné sur Colab ?

La L4 a terminé le modèle standard de graine 0. Le [journal vérifié à l’étape 80 000](output/verification/colab-main-0-paper-80000.json) donne 1 885 314 paramètres. Le modèle apprend à partir de tableaux simulés à la volée. La branche de sélection compare les probabilités à la liste connue des variables utiles. La branche de prédiction observe les colonnes retenues et apprend à donner une forte probabilité aux réponses de test. L’entraînement combine ces deux erreurs à poids égal. Après les premiers 10 %, le réseau utilise aussi des sous-ensembles tirés selon ses propres probabilités.

Le calcul utilise AdamW, avec une montée du taux d’apprentissage pendant 1 600 étapes jusqu’à 0,0003 puis une décroissance en cosinus. Le plafond de variables passe de 50 à 200 puis à 500. Sur L4, cinq processus préparent les données en avance. Un lot volumineux peut être traité par morceaux avant une seule mise à jour des poids. Chaque reprise restaure aussi les informations accumulées par l’optimiseur.

| Étapes incluses dans cet export | GPU | Précision mixte | Mises à jour |
|---|---|---|---:|
| 1 à 36 662 | A100 | BF16 | 36 662 |
| 36 663 à 48 067 | T4 | FP16 | 11 405 |
| 48 068 à 80 000 | L4 | BF16 | 31 933 |

Les [compteurs finaux](output/verification/stream_check.csv) confirment les 10 320 375 tableaux et les 27 999 116 703 cellules prévus par notre générateur. L’article mentionne une RTX 4090 et le BF16. Le changement de matériel et le passage au FP16 sur T4 peuvent modifier les arrondis et la trajectoire des poids. Les [mesures GPU par phase](output/verification/a100/production.csv) détaillent le temps d’entraînement.

Les [230 indicateurs centrés sur le standard](output/verification/standard_scope.csv) se répartissent sur 16 tableaux. Parmi eux, 174 peuvent être calculés sans méthode concurrente, 39 utilisent des comparaisons par paire et 17 demandent aussi l’ensemble des tests de la famille statistique pour la correction de Holm. Ces nombres incluent les indicateurs répétés d’un tableau à l’autre. Ils décrivent le périmètre des tests et ne mesurent aucun degré d’accord numérique.

## Les 20 tableaux du papier

Les effectifs ci-dessous sont les **cibles par modèle**, sauf mention contraire. Le [détail des tests](output/budget/jobs.csv) et la [couverture étendue](output/extended/coverage.csv) indiquent quels effectifs ont réellement été atteints. Des tableaux différents partagent les mêmes observations.

| Tableaux | Question de l’article | Expérience reconstruite |
|---|---|---|
| 1, 2, 15, 16 · figure 1 | Les variables utiles sont-elles mieux classées qu’avec les autres méthodes ? | 144 configurations × 50 simulations, soit 7 200 jeux. Classement, proportion de variables utiles retrouvées, proportion d’erreurs parmi les sélections et récupération exacte. Comparaisons sur les mêmes jeux, intervalles à 95 %, test de Wilcoxon et correction de Holm. Le tableau 2 reprend une partie du 15. |
| 3 et 20 | Quel avantage reste-t-il avec 20 variables ? | 48 configurations × 50, soit 2 400 jeux, dont une comparaison avec LinearPFN. Pour TabPFN avec SHAP, l’article limite la comparaison à 960 jeux. |
| 4 et 18 · figure 2 | Retrouve-t-on **toutes** les bonnes variables sans sélectionner les autres ? | Six scénarios, 100, 300 ou 800 lignes, trois dimensions, trois corrélations, deux rapports signal sur bruit et 30 répétitions, soit 9 720 jeux. Le tableau 4 résume des lignes du 18. |
| 5 | Le mélange de simulations utilisé à l’entraînement est-il important ? | Réentraîner le standard sans la famille des interactions pures, sans le régime d’effets faibles et avec des effets principaux systématiques dans la famille des interactions par paires. Comparer les classements et la détection dans le scénario C. Plusieurs changements sont simultanés. |
| 6 · figure 3 | Quelle fréquence d’interactions pures faut-il à l’entraînement pour les reconnaître ? | Poids de 0, 1, 3, 12 et 30 %. Une graine à 0 %, deux pour chaque autre poids. Pour chacun des neuf modèles, 6 nombres de lignes × 5 rapports signal sur bruit × 100 jeux, soit 3 000. Mesurer aussi le niveau d’information auquel la détection atteint 50 %. |
| 7 | Les probabilités du réseau approchent-elles celles d’un calcul bayésien exact ? | 2 000 problèmes de processus gaussiens à 6 à 12 variables. Énumérer les sous-ensembles possibles, comparer les probabilités, les sélections au seuil de 0,5 et la qualité des distributions prédictives. |
| 8 et 17 · figure 4 | Une probabilité annoncée de 70 % correspond-elle à environ 70 % de variables réellement utiles ? | 10 000 simulations tenues à l’écart de l’entraînement. Regrouper les probabilités en dix classes de même effectif, mesurer l’écart moyen pondéré (ECE), le plus grand écart et la calibration par sous-groupe. |
| 9 | Que perd-on ou gagne-t-on en prédiction par rapport à TabPFN ? | Réutiliser les 144 configurations principales. Comparer les erreurs sur de nouvelles lignes, en utilisant 64 tirages de sous-ensembles, le seuil de 0,5 et les véritables variables. La comparaison par paire exige les mêmes données de test pour les deux méthodes. |
| 10 · figure 5 | La procédure knockoff+ respecte-t-elle les seuils de 10 % et 20 % de fausses découvertes ? | 4 800 jeux avec deux constructions de témoins par jeu, covariance connue et covariance estimée. Mesurer le taux de fausses découvertes et la puissance. Les 20 contrôles d’échange de colonnes servent à vérifier l’implémentation. |
| 11 | Les conclusions changent-elles avec l’initialisation ? | Comparer les trois entraînements standard indépendants sur les mêmes tests. Une seule graine en taille originale ne permet pas de retrouver leur écart-type. |
| 12 | Les résultats tiennent-ils avec des variables réelles quand la vérité est connue ? | Superconductivité, criminalité aux États-Unis, Tecator et Topo 2.1. Simuler les réponses sur ces matrices. Sept combinaisons de source et taille × quatre scénarios × deux niveaux de bruit × 25, soit 1 400 jeux. |
| 13 | Avec de vraies réponses, le réseau sélectionne-t-il des variables ajoutées sans information utile ? | Sur 350 partitions des mêmes quatre sources, ajouter des colonnes permutées. Mesurer leur part dans la sélection et l’erreur prédictive relative à TabPFN. On ignore quelles variables réelles sont causalement utiles. |
| 14 | De quelles simulations le réseau apprend-il ? | Reconstituer la loi de génération, les dépendances, les effets utiles et le bruit. Cette table décrit des paramètres. Les contrôles de la distribution utilisent notamment 114 000 tâches. |
| 19 | Quelle part de l’erreur dépasse le bruit irréductible ? | Sur les 9 720 jeux de récupération exacte, comparer les erreurs rapportées à l’écart-type du bruit. Utiliser les prédictions moyennées, les prédictions avec les véritables variables et les moindres carrés sur ces mêmes variables. |
| Annexe C · figure 6 | Comment le seuil de détection change-t-il avec la fréquence d’une structure rare ? | Calcul bayésien exact sur un exemple simplifié. 35 configurations × 60 répétitions donnent 2 100 jeux, avec 304 structures candidates et sept poids. Cette expérience est indépendante du réseau. |

Les quatre scénarios principaux combinent une fonction de Friedman avec interactions (A), une somme non linéaire (B), des effets qui dépendent d’autres variables (C) et un réseau fixe (D). Pour le tableau 1, les 144 configurations viennent de 4 scénarios, 2 nombres de lignes (100 et 300), 3 nombres de variables (50, 200 et 500), 3 corrélations (0, 0,5 et 0,8) et 2 rapports signal sur bruit (1 et 5). Les scénarios linéaires à 5 et 10 variables utiles complètent le test de récupération exacte.

Les méthodes de comparaison comprennent notamment Lasso, Elastic Net, SCAD, MCP, BART, DART, GP-ARD, LassoNet et TabPFN. La comparaison par importance de permutation de TabPFN au tableau 1 porte sur 1 440 jeux dans l’article. Les petits essais de cette méthode à une seule composante restent signalés à part. Les variantes des méthodes et les choix d’implémentation figurent dans la [méthodologie](METHODOLOGY.md).

## Un exemple qui montre la limite d’une version réduite

L’AUPRC mesure la qualité du classement des variables utiles. Une valeur plus élevée indique un meilleur classement. Pour le tableau 1, les poids ci-dessous ont tous été évalués sur les **mêmes 7 200 jeux reconstruits**. Ils ne correspondent pas forcément aux tirages privés de l’auteur.

| Poids évalués | AUPRC | Interprétation |
|---|---:|---|
| Standard réduit, graine 0, 4 000 étapes | 0,6123 | Expérience à faible budget |
| Standard à lots d’origine, 48 067 étapes | 0,7845 | Jalon intermédiaire |
| Même réseau, 51 039 étapes | 0,7871 | Mesure intermédiaire complémentaire |
| [Standard final à lots d’origine](output/verification/main-80000/README.md), 80 000 étapes | 0,7975 | Entraînement et 7 200 cas terminés |
| Standard publié, tableau 1 | 0,754 | Référence de l’article sur ses propres jeux |

Le [détail par scénario](output/verification/panels/full_main_grid.csv) et la [comparaison entre les deux jalons](output/verification/interim-51039/paired.csv) montrent que les performances évoluent encore. On conserve les étapes finales prévues, même si une étape intermédiaire donne un chiffre plus proche de celui de l’article. La différence entre le standard réduit et le standard à lots d’origine combine les effets de la taille des lots, du calendrier, des données rencontrées et du matériel.

**Portée du résultat.** Le public dispose du [papier et de ses sources de composition](https://arxiv.org/abs/2610.21950). L’identifiant déterministe exact de chaque simulation et les poids fixes du scénario D ne sont pas fournis. Notre reconstruction fixe la graine 0 pour D et utilise 256 lignes de test synthétiques quand la taille est absente. La conformité d’un calendrier et le recalcul à l’identique de nos propres fichiers ne garantissent donc pas les valeurs publiées.
