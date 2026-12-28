# SelectPFN · Résultats sur quatre jeux OpenML

Le [standard de graine 0](../colab-main-0-paper-80000.json) a atteint les 80 000 mises à jour sur Colab. Les deux tests utilisent les mêmes quatre sources de données. Le premier garde les variables réelles et simule la réponse. Le second garde aussi la réponse réelle.

## Tableau 12 · Retrouver les variables actives

| Mesure | Jeux | Reproduction | Article |
|---|---:|---:|---:|
| AUPRC moyenne | 1400 | 0,5658 | 0,517 |
| Part de fausses découvertes | 1400 | 0,2435 | 0,21 |
| AUPRC sur superconduct | 400 | 0,5408 | 0,490 |
| AUPRC sur us_crime | 400 | 0,6570 | 0,613 |
| AUPRC sur tecator | 200 | 0,7441 | 0,694 |
| AUPRC sur topo_2_1 | 400 | 0,4104 | 0,361 |

Le classement des variables selon leur probabilité d’inclusion est meilleur en moyenne sur chacune des quatre sources dans ces simulations. La sélection des variables dont la probabilité dépasse 0,5 comprend aussi une part plus élevée de fausses découvertes. Les deux mesures ne répondent pas à la même question.

## Tableau 13 · Prédire la réponse réelle

On ajoute des copies de colonnes permutées. Leur part est comptée comme nulle pour les sélections vides. Les variables pertinentes parmi les colonnes d’origine restent inconnues.

| Mesure sur les 350 découpages | Reproduction | Article |
|---|---:|---:|
| Nombre moyen de variables retenues | 2,2114 | 1,6 |
| Nombre moyen de copies retenues | 0,2029 | 0,31 |
| Part de copies dans la sélection | 0,0912 | 0,116 |
| Rapport des erreurs de prédiction | 1,2270 | 1,325 |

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

Les colonnes indiquent le rapport des erreurs pour chaque source. Les [valeurs par jeu](response_pairs.csv) incluent les erreurs, le nombre de variables retenues et les variables ajoutées par permutation. Les découpages d’une même source se recoupent. Ces intervalles décrivent les découpages testés à poids fixes.

### Que changent les dernières étapes sur OpenML ?

Les mêmes données et découpages servent à évaluer les poids de la graine 0 à 36 662 et 80 000 étapes. La colonne « Variation » donne la valeur finale moins la valeur intermédiaire. Pour la RMSE, elle donne le rapport des erreurs en moyenne géométrique. Un rapport inférieur à 1 indique une erreur plus faible à la fin de l’entraînement.

| Tableau | Mesure | Cas | Variation et intervalle à 95 % | Baisses | Égalités | Hausses |
|---:|---|---:|---:|---:|---:|---:|
| 12 | AUPRC | 1 400 | 0,0238 [0,0203 à 0,0273] | 474 | 38 | 888 |
| 12 | Part de fausses découvertes | 1 400 | -0,0258 [-0,0385 à -0,0133] | 353 | 809 | 238 |
| 13 | Part de copies retenues | 350 | 0,0562 [0,0339 à 0,0785] | 8 | 298 | 44 |
| 13 | RMSE finale / intermédiaire | 350 | 0,9887 [0,9843 à 0,9935] | 240 | 0 | 110 |

Les [variations par jeu](openml_changes.csv) utilisent 2 000 rééchantillonnages appariés. Les intervalles décrivent ces découpages pour une seule trajectoire d’entraînement. Une hausse de l’AUPRC améliore le classement. Une baisse de la part de copies peut aussi refléter des sélections plus souvent vides.

Les [valeurs non arrondies et leurs intervalles](comparison.csv) indiquent les écarts avec les deux tableaux de l’article. Le [protocole de simulation](../../../METHODOLOGY.md) décrit les hypothèses de reconstruction.
