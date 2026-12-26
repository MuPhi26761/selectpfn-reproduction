# SelectPFN · point de reprise du 26 décembre 2026

**En pause.** Le modèle principal a été sauvegardé après la mise à jour **51 039 sur 80 000**. La machine Colab a été libérée et le carnet enregistré en mode inactif. Aucun redémarrage n’est programmé.

## État des expériences

| Série | Enregistré | Reste à faire |
|---|---:|---|
| Modèle principal, lots de 350 000 cellules | 51 039 / 80 000 | 28 961 mises à jour, puis évaluation du modèle final |
| Entraînements adaptés | 10 / 17 | Terminer six modèles et démarrer le grand réseau |
| Mises à jour adaptées | 41 435 / 52 000 | 10 565 |
| Évaluations adaptées | 28 / 44 | 19 958 cas mesurés sur 28 936 |
| Méthodes de comparaison | 41 / 42 | 25 permutations TabPFN sur les 144 cas du panel |
| Processus gaussien, calendrier long avec petits lots | 4 738 / 100 000 | Conserver les deux jalons à 25 000 et 100 000 |

Les séries ont des budgets et des objectifs différents. Leurs nombres de cas se recoupent. Les 36 550 résultats des neuf tests étendus incluent les premiers cas du panel adapté. Le [bilan](output/BILAN.md) et la [comparaison avec l’article](output/compare/index.html) distinguent les tests complets et les entraînements raccourcis.

## Reprise du calcul

Le [dernier export contrôlé](output/verification/colab-main-0-paper-51039.json) couvre 7 516 359 tâches et 17 864 511 375 cellules. La dernière tranche sur L4 a traité 2 972 mises à jour, à 1,096 seconde par mise à jour en moyenne. Le [journal des débits](output/verification/a100/production.csv) et les [essais d’optimisation](output/verification/a100/index.html) distinguent les mesures de production et les essais isolés.

Les poids et l’état d’AdamW restent dans la sauvegarde locale du projet. L’archive de mesures utilisée pour [recalculer les résultats](README.md) est distincte des fichiers d’entraînement. Le kit local de reprise est `output/colab/a100/recovery/SelectPFN-L4-reprise-51039.zip`. Sa cellule Python porte le même nom de base. La commande `python -m scripts.a100_recovery build 51039` permet de le reconstruire en présence des sauvegardes locales et des validations correspondantes.

1. Vérifier le matériel disponible, le nouveau tarif et le [budget cumulé](output/verification/a100/allowance.json). La dernière session utilisait une L4 avec BF16, cinq processus de chargement et deux lots d’avance par processus.
2. Pour le kit L4, restaurer à 51 039 en mode `restore` avec zéro minute sur une machine compatible. Le premier pas à calculer sera 51 040. Les kits à 48 067 et la variante à petits lots à 48 811 restent séparés.
3. Terminer les cinq modèles de pondération en cours, les variables de contrôle artificielles et le grand modèle. Reprendre les 25 cas manquants de permutation. Conserver les mêmes identifiants de simulation et poids pour les extensions.
4. Terminer l’évaluation de la sauvegarde à 7 698 étapes et les grilles de 7 200 cas aux étapes 7 698 et 21 543. Les neuf évaluations initiales à 21 543 sont complètes.
5. Après 80 000 étapes, réaliser les neuf évaluations finales, en priorité les 7 200 cas du tableau 1. Poursuivre ensuite le processus gaussien dans le budget restant et mettre à jour les comparaisons.

Les résultats numériques ne coïncident pas tous avec l’article. Les données publiques ne précisent pas intégralement les tirages de simulation et les poids fixes du scénario D.
