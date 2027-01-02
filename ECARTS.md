# SelectPFN · Pourquoi les résultats diffèrent-ils de l’article ?

Au tableau 1, l’AUPRC mesure la capacité à classer les variables utiles en tête. Plus elle est élevée, meilleur est le classement.

| Modèle | Étapes d’entraînement | AUPRC |
|---|---:|---:|
| Prototype à petits lots | 4 000 | 0,6123 |
| Modèle principal de cette reproduction | 80 000 | 0,7975 |
| Modèle principal de [l’article](https://arxiv.org/abs/2610.21950v1) | 80 000 | 0,754 |

**Pourquoi le prototype obtient-il un score plus faible ?** Pour limiter le coût de calcul, nous avons réduit la taille des lots et le nombre d’étapes. Le prototype a donc appris sur [24 332 jeux de données contre plus de 10 millions](output/budget/training.csv) pour notre modèle principal. Nous avons évalué les deux sur les [mêmes 7 200 jeux de test](analysis/gaps/training.csv).

**Pourquoi le modèle principal dépasse-t-il le score publié ?** [Environ trois quarts de l’écart](analysis/gaps/localization.csv) se concentrent dans le scénario D. Un réseau distinct y génère la réponse à prédire. L’article décrit comment tirer ses poids au hasard, sans préciser les valeurs obtenues. Certains tirages rendent les variables utiles plus faciles à repérer.

Sur 72 cas du scénario D, nous avons gardé le même SelectPFN et changé uniquement le tirage du réseau générateur. L’AUPRC passe de **0,8071** avec notre tirage initial à **0,7017** en moyenne sur [64 autres tirages](analysis/gaps/generator_summary.csv).

**Que peut-on conclure ?** La difficulté des simulations peut expliquer une partie de l’écart. L’article ne précise pas non plus [comment fixer les tirages aléatoires de chaque jeu de test](METHODOLOGY.md#paired-data-and-seeds). Les deux études portent donc sur des données différentes. Le score supérieur ne suffit pas à conclure que notre modèle est meilleur.

<details>
<summary>English summary</summary>

The prototype used fewer updates and smaller batches to fit the compute budget. It scored 0.6123 AUPRC on the same 7,200 test datasets where our full-length run scored 0.7975. About three quarters of the gap between 0.7975 and the published 0.754 comes from design D. A separate network generates its response, and the paper omits the exact weights. Changing those weights while keeping SelectPFN fixed substantially changed the score. The two studies used different simulations, so the higher score alone does not establish that our model is better.

</details>
