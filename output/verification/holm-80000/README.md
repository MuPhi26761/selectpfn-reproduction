# Que peut-on établir sur les corrections de Holm ?

Les tableaux 15 et 20 appliquent la correction de Holm à 27 et 8 comparaisons. Pour le standard à 80 000 étapes, nous disposons de douze tests complets sur [7 200 jeux](../main-80000/standard_pairs.csv) et de trois tests complets sur [2 400 jeux](../low-80000/standard_pairs.csv). Les autres tests restent libres de prendre n’importe quelle valeur entre 0 et 1.

Les bornes imposent **13 affichages identiques** et **2 différents** de ceux de l’article. Pour 2 comparaisons, le test brut est incomplet. Les familles restent ouvertes. Ces déductions ne comptent pas dans le nombre de résultats expérimentaux entièrement reproduits.

Les bornes sont exprimées en logarithmes décimaux. Une borne supérieure de −310 signifie que la probabilité ajustée ne peut pas dépasser 10⁻³¹⁰. L’arrondi montré ici intervient après la comparaison aux seuils publiés.

| Tableau | Comparaison du standard avec | Article | Borne basse | Borne haute | Conclusion |
|---:|---|---:|---:|---:|---|
| 15 | bart | `<1e-300` | -989,47 | -988,27 | Même affichage |
| 15 | dart | `<1e-300` | -1000,17 | -999,39 | Même affichage |
| 15 | dc | `<1e-300` | -1112,52 | -1112,06 | Même affichage |
| 15 | enet | `<1e-300` | -1007,20 | -1006,66 | Même affichage |
| 15 | gpard | `<1e-300` | -1006,66 | -1006,06 | Même affichage |
| 15 | group | `<1e-300` | -1133,41 | -1133,04 | Même affichage |
| 15 | hsic | `<1e-300` | -1123,00 | -1122,58 | Même affichage |
| 15 | lasso | `<1e-300` | -1005,85 | -1005,17 | Même affichage |
| 15 | lassonet | `<1e-300` | -1124,48 | -1124,08 | Même affichage |
| 15 | mcp | `<1e-300` | -1047,30 | -1046,81 | Même affichage |
| 15 | scad | `<1e-300` | -998,42 | -997,49 | Même affichage |
| 15 | sparse | `<1e-300` | -1170,33 | -1169,97 | Même affichage |
| 15 | tab_perm | `2.3e-183` | — | — | Test incomplet |
| 20 | dart | `1.0e-282` | -287,38 | -286,83 | Affichage différent |
| 20 | lasso | `<1e-300` | -317,32 | -316,90 | Même affichage |
| 20 | linear | `6.0e-123` | -134,89 | -134,11 | Affichage différent |
| 20 | tab_shap | `3.5e-106` | — | — | Test incomplet |

## Calcul des bornes

Pour une famille de taille *m*, on trie les *k* probabilités brutes connues dans l’ordre croissant. Pour la valeur de rang *i*, en commençant à 1, le multiplicateur est compris entre *k − i + 1* et *m − i + 1*. On prend le maximum cumulé de chaque série de produits, plafonné à 1. Un test inconnu placé avant une valeur connue ne peut excéder le produit de cette prochaine valeur par son multiplicateur maximal. Les deux extrêmes correspondent à toutes les valeurs inconnues fixées à 0 ou à 1.

La [table numérique](bounds.csv) conserve les logarithmes avant arrondi, y compris pour les très petites probabilités que le calcul en double précision écrit comme zéro. La commande `python -m scripts.standard_bounds` refait cette vérification sans entraînement.
