# SelectPFN · Bilan de la reproduction

Cette version correspond à l’archive de mesures `20e6dd71a6f02bb3…`. Les chiffres ci-dessous concernent les résultats sauvegardés et vérifiés. Un calcul encore en cours peut être plus avancé.

**Le rendu des 59 pages a été reproduit. Les résultats expérimentaux diffèrent encore.** Le [contrôle du PDF](../reference/render_audit.json) compare le texte et les pixels à 144 ppp. Le recalcul indépendant des tableaux et figures à partir des données sauvegardées a reproduit les fichiers numériques de cette version à l’octet près.

[Comparer les résultats](compare/index.html) · [Tableaux et figures en PDF](pdf/SelectPFN-comparison.pdf) · [Tableau de bord](budget/index.html) · [Rapport de recherche](pdf/SelectPFN-independent.pdf)

## Avancement du protocole adapté

| Travail | Terminé | Prévu |
|---|---:|---:|
| Entraînements | 12 | 17 |
| Mises à jour des paramètres | 45 194 | 52 000 |
| Évaluations des modèles | 30 | 44 |
| Cas mesurés pour ces modèles | 21 158 | 28 936 |
| Comparaisons avec les autres méthodes | 42 | 42 |
| Cas mesurés pour les comparaisons | 18 906 | 18 906 |

Chaque entraînement adapté conserve les dimensions du réseau, les familles de simulations et les tailles maximales de tableaux. Il utilise 5 % des mises à jour avec une cible de 16 000 cellules par lot au lieu de 350 000. Le coût d’une mise à jour dépend des dimensions et du modèle.

## Résultats principaux

L’AUPRC mesure la qualité du classement des variables pertinentes. Une valeur plus élevée est préférable. Chaque colonne ci-dessous utilise les mêmes cas pour les méthodes présentées. Les 720 premiers cas font partie des 7 200.

| Modèle | Étapes | AUPRC sur 720 cas | AUPRC sur 7 200 cas |
|---|---:|---:|---:|
| Adapté · main-0 | 4 000 | 0,6104 | 0,6123 |
| Adapté · main-1 | 4 000 | 0,6200 | 0,6213 |
| Adapté · main-2 | 4 000 | 0,6208 | 0,6239 |
| Adapté · ablation | 4 000 | 0,6117 | 0,6116 |
| Lots d’origine | 36 662 | 0,7754 | 0,7805 |
| Lots d’origine | 48 067 | 0,7809 | 0,7845 |

Pour les trois graines d’entraînement, la moyenne des modèles adaptés passe de **0,6171** à **0,6192** en étendant le test. La moyenne publiée au tableau 11 est de **0,750**. L’augmentation du nombre de cas modifie peu la moyenne.

L’entraînement principal sur Colab avec les lots d’origine a été vérifié jusqu’à **53 330 étapes sur 80 000**. Le tableau 1 indique 0,754 pour le modèle final. Les mesures intermédiaires ne permettent pas de conclure sur la valeur finale.

Le [suivi GPU](verification/a100/README.md) distingue les essais de vitesse de l’entraînement du modèle principal. Le [carnet Colab](colab/gpu/SelectPFN_GPU.ipynb) reprend les lots d’origine à 48 067 étapes sur G4, L4 ou T4. La commande `python -m scripts.build_gpu` reconstruit son kit à partir du [point de départ vérifié](colab/a100/SelectPFN-A100-48067.zip).

[Comparaison sur NVIDIA L4](verification/a100/index.html). Le débit a augmenté de **13,6 %** sur les deux séries de validation réunies. Ces mesures incluent la génération des données. Les essais ont utilisé des copies indépendantes.

Une copie du modèle à l’étape 48 067 est passée à des lots de 16 000 cellules pour la suite. Cette [expérience distincte](verification/continuation-transfer.json) a atteint 48 811 étapes. Elle conserve l’état de l’optimiseur et le calendrier du taux d’apprentissage.

[Dix groupes indépendants de cas](verification/panels/full_main_blocks.csv) permettent de vérifier la variabilité d’un test à cinq répétitions par configuration, à poids fixes.

### Comment le changement du mélange d’entraînement affecte-t-il les résultats ?

Les deux modèles adaptés ont reçu 4 000 mises à jour. La variante du tableau 5 retire la famille d’interactions pures, redistribue les poids et modifie le tirage de certains coefficients. On soustrait son AUPRC à celle du modèle principal sur chaque jeu de données. Un écart positif favorise le modèle principal.

| Scénario | Cas appariés | Principal | Variante | Écart | Intervalle à 95 % |
|---|---:|---:|---:|---:|---:|
| Ensemble | 7 200 | 0,6123 | 0,6116 | 0,0007 | [-0,0009 à 0,0023] |
| A | 1 800 | 0,7375 | 0,7576 | -0,0201 | [-0,0228 à -0,0173] |
| B | 1 800 | 0,7287 | 0,7548 | -0,0260 | [-0,0290 à -0,0232] |
| C | 1 800 | 0,3552 | 0,3072 | 0,0480 | [0,0446 à 0,0517] |
| D | 1 800 | 0,6277 | 0,6267 | 0,0011 | [-0,0014 à 0,0035] |

L’article indique un écart de 0,026 sur l’ensemble et de 0,106 sur C. Les [intervalles appariés](verification/panels/ablation_by_design.csv) reposent sur 2 000 rééchantillonnages des cas, à poids fixes. Ils ne mesurent pas la variation entre entraînements.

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

Les [comparaisons appariées](verification/panels/tab_prediction_pairs.csv) couvrent 144 configurations. Chaque extension à cinq répétitions inclut la première. L’article en utilise 50. Les intervalles reposent sur 2 000 rééchantillonnages des jeux de données à poids fixes.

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

## Dans quelle mesure les chiffres coïncident-ils ?

- Le protocole adapté fournit **535 des 848 estimations**. 31 respectent l’arrondi ou l’inégalité publiée. Sur les 525 estimations avec toutes les statistiques associées, 25 satisfont aussi ces comparaisons.
- À l’échelle d’origine, **15 des 231 estimations entièrement comparables** concordent avec toutes leurs statistiques associées. Ces résultats incluent des méthodes de référence. Les comptes des différents protocoles se recoupent.
- Les 848 estimations comptent les répétitions entre tableaux. Les effectifs sont suivis séparément. Un accord après arrondi ne prouve pas une identité des valeurs avant arrondi.
- Les [sources publiques](verification/public_material.json) consultées ne fournissent ni les poids de l’auteur ni la convention exacte de hachage des simulations. Le tirage des poids du réseau du scénario D reste inconnu. Le texte et le tableau 20 donnent deux bornes différentes pour la même comparaison avec LinearPFN, 0,054 et 0,053.

## Budget et reprise

Au relevé du 27/12/2026 à 03 h 30 UTC, Colab comptait 15 sessions libérées. La durée des connexions et leurs tarifs donnent une consommation estimée de **65,24 unités** sur les 150 autorisées. Après une réserve de 8 unités, le [budget disponible](verification/a100/allowance.json) est estimé à 76,76 unités.

1. Pour recalculer les résultats sans entraînement, ouvrez [le notebook CPU](../SelectPFN_Replay.ipynb) dans Colab avec le fichier **SelectPFN-records.zip** de la même version.
2. Pour reproduire le protocole adapté, utilisez [le notebook de budget](../SelectPFN_Budget.ipynb). Vérifiez le tarif et le temps restant avant toute utilisation payante.
3. Pour reprendre le modèle principal avec des lots plus petits, ouvrez [le notebook de reprise](colab/SelectPFN_Continue.ipynb). Les archives de poids sont indépendantes du ZIP de mesures.

## Couverture détaillée

| Modèle | Mises à jour vérifiées | Objectif adapté |
|---|---:|---:|
| main-0 | 4 000 | 4 000 |
| main-1 | 4 000 | 4 000 |
| main-2 | 4 000 | 4 000 |
| large | 0 | 6 000 |
| ablation | 4 000 | 4 000 |
| omega-00-0 | 2 000 | 2 000 |
| omega-01-0 | 2 000 | 2 000 |
| omega-01-1 | 2 000 | 2 000 |
| omega-03-0 | 2 000 | 2 000 |
| omega-03-1 | 2 000 | 2 000 |
| omega-12-0 | 2 000 | 2 000 |
| omega-12-1 | 1 913 | 2 000 |
| omega-30-0 | 1 732 | 2 000 |
| omega-30-1 | 1 756 | 2 000 |
| knockoff | 2 793 | 3 000 |
| gp | 5 000 | 5 000 |
| gp-large | 4 000 | 4 000 |

Le [registre des évaluations](budget/report/panel_coverage.csv) indique les cas terminés et restants pour chaque étude et chaque méthode. La [comparaison complète](compare/results.csv) conserve les résultats sans arrondi, les effectifs et les absences de mesure.
