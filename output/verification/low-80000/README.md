# SelectPFN · Résultats du modèle standard de graine 0

Cet extrait couvre une ligne du tableau 3. Il compare les données indépendantes de la reproduction et les valeurs publiées. Les 50 répétitions de chacune des 48 configurations ont été vérifiées.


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

Les [valeurs non arrondies](comparison.csv) proviennent des poids du [modèle final](../colab-main-0-paper-80000.json). Les simulations reposent sur les [choix de reconstruction](../../../EXPERIENCES.md). L’article ne donne ni l’algorithme exact de génération des graines par jeu ni les poids du réseau du scénario D.
