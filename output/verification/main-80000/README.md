# SelectPFN · Évaluation du modèle standard sur 7 200 jeux

Les [poids de graine 0](../colab-main-0-paper-80000.json) ont terminé 80 000 mises à jour. Les 144 configurations ont chacune 50 répétitions dans cette simulation indépendante. Les 12 méthodes du tableau 15 présentes ici ont les mêmes 7 200 jeux de test. L’étude de permutation de TabPFN et les comparaisons du grand modèle suivent un protocole distinct.

### Tableau 1 · Modèle final à 80 000 étapes

Sur les 7 200 jeux de test, chaque estimation est suivie de son intervalle à 95 %. L’écart est la mesure moins la valeur publiée. Une valeur plus faible est préférable pour la part de fausses découvertes et plus élevée pour les quatre autres mesures.

| Mesure | Modèle Colab | Article · 80 000 étapes | Écart |
|---|---:|---:|---:|
| Aire sous la courbe précision-rappel | 0,7975 [0,7921 à 0,8028] | 0,754 [0,748 à 0,759] | 0,0435 |
| Aire sous la courbe ROC | 0,9400 [0,9380 à 0,9421] | 0,922 [0,919 à 0,924] | 0,0180 |
| Part des variables utiles retrouvées | 0,6704 [0,6635 à 0,6775] | 0,612 [0,605 à 0,619] | 0,0584 |
| Part de fausses découvertes | 0,0725 [0,0688 à 0,0762] | 0,070 [0,066 à 0,073] | 0,0025 |
| Récupération exacte | 0,2447 [0,2350 à 0,2553] | 0,192 [0,183 à 0,202] | 0,0527 |

Les [intervalles par étape](main_intervals.csv) proviennent de 2 000 rééchantillonnages de jeux entiers à poids fixes. Ils décrivent la variabilité sur les jeux de test. L’incertitude entre entraînements demande plusieurs graines.

### Que changent les 31 933 dernières mises à jour ?

Les deux étapes du même entraînement sont évaluées sur les mêmes 7 200 jeux. Les 720 premiers cas sont inclus dans ces 7 200 jeux. On soustrait la valeur à 48 067 étapes de la valeur finale. Une baisse est favorable pour la part de fausses découvertes. Les quatre autres mesures s’améliorent quand elles augmentent.

| Mesure | 48 067 étapes | 80 000 étapes | Écart apparié et intervalle à 95 % |
|---|---:|---:|---:|
| AUPRC | 0,7845 | 0,7975 | 0,0130 [0,0120 à 0,0140] |
| AUROC | 0,9364 | 0,9400 | 0,0036 [0,0031 à 0,0040] |
| Variables utiles retrouvées | 0,6516 | 0,6704 | 0,0187 [0,0168 à 0,0207] |
| Part de fausses découvertes | 0,0828 | 0,0725 | -0,0103 [-0,0130 à -0,0075] |
| Sélection exacte | 0,2117 | 0,2447 | 0,0331 [0,0268 à 0,0390] |

Les [intervalles appariés](full_main_contrasts.csv) utilisent les mêmes jeux dans les deux colonnes à chaque rééchantillonnage. Ils décrivent les écarts entre ces deux jeux de poids sur les simulations reconstruites. La variabilité entre graines d’entraînement reste à mesurer à cette échelle.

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

La figure donne des lectures approximatives. En tenant compte des arrondis des tableaux, la contribution de D à 80 000 étapes se situe entre 0,0312 et 0,0337. Ces [bornes d’arrondi](main_designs.csv) décrivent la précision du texte publié. Elles ne mesurent pas la variabilité statistique.

Les poids fixes du réseau qui génère les réponses de D sont inconnus. La décomposition localise les écarts sans en établir la cause. Les quatre scénarios restent dans le résultat principal.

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

Les [différences par méthode](standard_pairs.csv) incluent aussi la valeur p bilatérale du test de Wilcoxon et son logarithme décimal, qui reste lisible quand la valeur calculée est trop petite pour être représentée directement. Les corrections de Holm demandent la famille complète. Les comparaisons avec TabPFN ont leurs propres effectifs et le grand réseau nécessite un entraînement distinct. Les choix de réimplémentation peuvent influencer les écarts, notamment pour Group-MCP et le réseau bayésien parcimonieux.

Les [valeurs non arrondies](comparison.csv) regroupent les résultats complets du standard pour les tableaux 1 et 16 et les douze comparaisons disponibles du tableau 15. La [grille complète par scénario et par étape](full_main_grid.csv) distingue les 720 premiers cas des 6 480 supplémentaires. Le [protocole](../../../METHODOLOGY.md) décrit les choix de reconstruction et le calcul des intervalles.
