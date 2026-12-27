# SelectPFN · pause du 27 décembre 2026

**Tous les calculs sont arrêtés.** Le modèle principal est sauvegardé après **53 330 mises à jour sur 80 000**. Le prochain pas sera le 53 331. À 03 h 30 UTC, le gestionnaire Colab affichait zéro session active et zéro unité par heure. Aucun redémarrage automatique n’est prévu.

## État vérifié

| Série | Enregistré | Reste à faire |
|---|---:|---|
| Modèle principal, lots de 350 000 cellules | 53 330 / 80 000 | 26 670 mises à jour, puis neuf études sur les poids finaux |
| Modèles adaptés | 12 / 17 | Finir les trois variantes de pondération et le modèle knockoff, puis entraîner le grand réseau |
| Mises à jour adaptées | 45 194 / 52 000 | 6 806 |
| Évaluations adaptées | 30 / 44 | 21 158 cas sur 28 936 |
| Méthodes de comparaison du panel adapté | 42 / 42 | 18 906 cas contrôlés sur 18 906 |
| Processus gaussien, lots de 16 000 cellules | 9 927 / 100 000 | Première évaluation à 25 000, seconde à 100 000 |

Le [dernier export vérifié](output/verification/colab-main-0-paper-53330.json) contient les poids et l’état de l’optimiseur après 7 777 339 tâches et 18 666 800 832 cellules. Le [contrôle de continuité](output/verification/segments/main-51039-53330.json) couvre les 2 291 nouvelles mises à jour sur L4, soit 260 980 tâches en 2 541 secondes. Les [mesures de débit](output/verification/a100/production.csv) et les [essais d’optimisation](output/verification/a100/index.html) séparent entraînement et tests de vitesse.

Le [budget cumulé](output/verification/a100/allowance.json) est estimé à 65,24 unités sur les 150 autorisées pour 15 sessions libérées. Il reste environ 84,76 unités, dont **76,76 utilisables** après réserve de 8. Vérifier la disponibilité, le tarif et le budget effectif à la prochaine reprise.

## Résultats déjà disponibles

- Le [bilan](output/BILAN.md) et la [comparaison avec l’article](output/compare/index.html) distinguent les résultats à l’échelle d’origine et ceux du protocole adapté. Dix évaluations des modèles adaptés atteignent l’effectif de test original, soit 39 550 observations en comptant les cas initiaux.
- Les quatre jalons à 7 698, 21 543, 36 662 et 48 067 étapes ont chacun leurs neuf évaluations sur 4 998 cas. Sur 720 cas communs, l’AUPRC passe successivement par 0,7120, 0,7333, 0,7754 et 0,7809.
- Le [diagnostic complémentaire](output/verification/interim-51039/paired.csv) sur 7 200 cas donne une AUPRC de 0,787086 à 51 039, contre 0,784454 à 48 067. Ce diagnostic laisse inchangés les cinq jalons de la courbe. L’étape 53 330 correspond à la sauvegarde de l’entraînement. Elle n’a pas été évaluée.
- Le test TabPFN par permutation couvre 144 cas avec une seule composante. L’article en utilise huit sur 1 440 cas. La comparaison de prédiction avec huit composantes utilise séparément les mêmes jeux d’entraînement et de test pour chaque paire de modèles.

Les expériences indépendantes donnent des résultats différents de ceux de l’article. Les données publiques ne précisent pas intégralement le hachage des simulations et les poids fixes du scénario D. Le rendu des 59 pages a été vérifié séparément.

## Reprise sur demande

1. Employer le kit local `output/colab/a100/recovery/SelectPFN-L4-reprise-53330.zip` et le carnet inactif du même nom. En présence des fichiers locaux, `python -m scripts.resume_notebook 53330 --limit 30` les reconstruit. Vérifier le tarif, restaurer à 53 330 en mode `restore` avec zéro minute, puis reprendre par tranches de 60 minutes au plus. Garder la même configuration L4 validée. Une variante à petits lots à 48 811 reste séparée.
2. Reprendre localement les variantes omega-12-1, omega-30-0 et omega-30-1 à 1 913, 1 732 et 1 756 sur 2 000, puis les évaluer. Le modèle knockoff est à 2 793 sur 3 000. Il sera suivi des contrôles de signe, du test knockoff et du grand modèle à 6 000 étapes.
3. Compléter le test principal à 21 543 étapes (4 852 sur 7 200) puis à 7 698 étapes. Poursuivre les extensions des tests de pondération, de support et de calibration. TabPFN a produit 157 prédictions sur les 720 prévues pour cinq répétitions. Chaque extension doit conserver ses cas initiaux à l’identique.
4. Conserver le segment GP de 4 739 à 9 927. Fournir son ZIP et son empreinte à `scripts.local_gp_snapshot --prior` au prochain jalon local ou utiliser `scripts.gp_series --local-segment` avant les segments Colab. Les points à 25 000 et 100 000 seront comparés sur les mêmes 2 000 tâches.
5. Au terme des 80 000 mises à jour, faire les neuf évaluations et compléter d’abord les 7 200 cas du tableau 1. Utiliser `scripts.final_panel` pour vérifier les observations, puis figer la version finale.

La [relecture CPU](README.md) utilise le carnet et les mesures de la même version. Les poids récents, l’état d’AdamW, le carnet de session et les relevés détaillés du compte sont conservés dans la sauvegarde privée locale.
