# SelectPFN · Résultats du modèle standard de graine 0

Cet extrait couvre une ligne du tableau 3 et trois comparaisons du tableau 20. Il compare les données indépendantes de la reproduction et les valeurs publiées. Les 50 répétitions de chacune des 48 configurations ont été vérifiées.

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

### Sur combien de jeux le modèle standard classe-t-il mieux les variables utiles ?

Chaque ligne compare le standard de graine 0 à une autre méthode sur les mêmes jeux. Une victoire correspond à une AUPRC strictement supérieure. Les égalités sont comptées séparément. L’écart moyen tient aussi compte de losses’ampleur de chaque gain ou perte. Les intervalles à 95 % reposent sur 2 000 rééchantillonnages de paires entières.

**Tableau 20 · 2 400 jeux par méthode**

| Méthode | Victoires | Égalités | Défaites | Écart moyen et intervalle | Écart publié |
|---|---:|---:|---:|---:|---:|
| LinearPFN | 1 401 | 570 | 429 | 0,0503 [0,0466 à 0,0540] | 0,050 |
| DART | 1 771 | 534 | 95 | 0,1774 [0,1704 à 0,1847] | 0,173 |
| Lasso | 1 947 | 268 | 185 | 0,2180 [0,2097 à 0,2258] | 0,197 |

Les [différences par méthode](standard_pairs.csv) incluent aussi la valeur p bilatérale du test de Wilcoxon et son logarithme décimal, qui reste lisible quand la valeur calculée est trop petite pour être représentée directement. Les corrections de Holm demandent la famille complète. Les comparaisons avec TabPFN ont leurs propres effectifs et le grand réseau nécessite un entraînement distinct. Les choix de réimplémentation peuvent influencer les écarts, notamment pour Group-MCP et le réseau bayésien parcimonieux.

**La différence avec LinearPFN s’arrondit à +0,050**, comme dans l’article. Notre intervalle à 95 % s’arrondit à [0,047 à 0,054], contre [0,046 à 0,054] dans l’article. Les deux méthodes obtiennent des AUPRC plus élevées sur nos simulations que dans le papier. Leur écart est proche. Les [résultats détaillés du tableau 20](table20.csv) distinguent la moyenne, les bornes et le test de Wilcoxon.

Chaque comparaison vérifie les identifiants des 2 400 jeux et leurs empreintes numériques. Pour Lasso, une paire de signatures diffère du fait de l’arrondi à la dixième décimale. Le contrôle a reconstruit les deux empreintes et vérifié la proximité avec la limite d’arrondi. Le [protocole](../../../METHODOLOGY.md) décrit les contrôles entre machines.
