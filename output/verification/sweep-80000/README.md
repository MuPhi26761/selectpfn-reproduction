# SelectPFN · Détection des interactions


### Tableau 6 · Détection des interactions par le standard à 80 000 étapes

Cette ligne utilise 3 000 jeux reconstruits, soit 100 répétitions des 30 configurations. Les 20 premières répétitions de chaque configuration font partie de ce total. On examine ici les variables x₃ et x₄ du terme sinusoïdal. Le tableau distingue le nombre de jeux où les deux variables sont retenues et la part de variables retrouvées parmi les 200 possibles.

| Lignes | Signal/bruit | Aucune | Une seule | Les deux | Détections | Taux | Article |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 800 | 5 | 3 | 3 | 94 | 191 / 200 | 0,955 | 0,97 |
| 1 000 | 20 | 0 | 0 | 100 | 200 / 200 | 1,000 | 1,00 |

L’AUPRC moyenne est de **0,9202** contre 0,905 dans l’article. Le seuil d’information auquel la probabilité ajustée de détection atteint 50 % vaut **197,6** [186,9 à 208,3], contre 249 [236 à 262]. Chaque rééchantillonnage garde les deux variables du même jeu ensemble. Pour le produit x₁x₂, les seuils sont `<56` dans nos calculs et `<56` dans l’article.

Les [effectifs par configuration](standard_sweep.csv) permettent de retrouver chaque taux. Les variations du poids d’interaction ω demandent des entraînements distincts.

Les [valeurs non arrondies](comparison.csv) proviennent des poids du [standard entraîné sur Colab](../colab-main-0-paper-80000.json). Nous ajustons une régression logistique en fonction du logarithme de l’indice d’information. Un second calcul, à partir des 30 configurations regroupées, vérifie le seuil de détection. Les intervalles reposent sur 2 000 rééchantillonnages. Les données proviennent d’une simulation indépendante et l’indice utilise les variances théoriques décrites dans le [protocole](../../../METHODOLOGY.md).
