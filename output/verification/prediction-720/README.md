# Tableau 9 · Les 720 premières comparaisons avec TabPFN

Sur les simulations, le modèle à 80 000 étapes obtient une erreur de prédiction inférieure de **4,85 %** à celle de TabPFN. L’article indique une baisse de 5,4 %. Les nombres de répétitions diffèrent. Les résultats restent provisoires.

| Évaluation | Jeux | Répétitions | RMSE / TabPFN et intervalle à 95 % | Rapports > 1,05 | Maximum |
|---|---:|---:|---:|---:|---:|
| Standard réduit à 4 000 étapes | 720 | 5 | 1,1915 [1,1653 à 1,2191] | 116 / 144 | 1,5977 |
| Standard final, première répétition | 144 | 1 | 0,9468 [0,9328 à 0,9593] | 4 / 144 | 1,0596 |
| Standard final, cinq répétitions | 720 | 5 | 0,9515 [0,9418 à 0,9606] | 0 / 144 | 1,0353 |
| Standard de l’article | 7 200 | 50 | 0,946 [0,936 à 0,955] | 0 / 144 | 1,039 |

Chaque configuration garde son propre ensemble de test pour les deux méthodes. On moyenne leurs erreurs sur les répétitions avant de diviser les deux moyennes. Le rapport global est la moyenne géométrique des 144 rapports. Les intervalles reposent sur 2 000 rééchantillonnages des configurations. Les 144 premiers jeux sont inclus dans la série de 720.

| Scénario | Configurations où le standard final prédit mieux | RMSE / TabPFN | Maximum |
|---|---:|---:|---:|
| A | 24 / 36 | 0,9844 | 1,0353 |
| B | 31 / 36 | 0,9538 | 1,0174 |
| C | 36 / 36 | 0,8955 | 0,9971 |
| D | 32 / 36 | 0,9750 | 1,0145 |

Le standard final obtient une erreur plus faible dans **123 configurations sur 144**. Dans les 21 autres, la hausse ne dépasse pas 3,53 %. Ce décompte porte sur les moyennes des cinq répétitions. La comparaison avec les réponses observées des [quatre sources OpenML](../openml-80000/README.md) donne un avantage à TabPFN.

Les [six mesures](table9_estimates.csv) conservent les chiffres avant arrondi. Le [détail par configuration](table9_settings.csv) permet de [regrouper les résultats](groups.csv) par scénario, taille, nombre de variables, corrélation ou rapport signal sur bruit. La commande `python -m scripts.prediction_groups` vérifie les totaux et recalcule ces regroupements.
