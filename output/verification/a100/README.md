# SelectPFN sur A100

**Mesures A100 en attente.** Aucune accélération n’est encore établie pour cette reprise.

## Protocole et mesures de contrôle

Le modèle principal repart de la sauvegarde vérifiée à 48 067 étapes, avec l’état d’AdamW et sa courbe de taux d’apprentissage. La référence emploie PyTorch, la précision mixte BF16, AdamW fusionné, cinq processus et deux lots anticipés par processus. Le modèle a six couches et une largeur de 128. Il vise 350 000 cellules par mise à jour, avec le tirage des tables en ligne, le sous-échantillonnage du modèle et l’écrêtage du gradient à 1. La limite de découpage en micro-lots change uniquement la répartition du calcul d’une mise à jour. Le plan suit la section sur l’entraînement de [SelectPFN, version 1](https://arxiv.org/abs/2610.21950v1).

Les étapes 1 à 36 662 ont utilisé une A100 en BF16, puis les étapes 36 663 à 48 067 un T4 en FP16. Les essais temporaires repartent du même point et sont écartés de la trajectoire. Le modèle à lots réduits de 16 000 cellules reste une expérience distincte.

Les 40 lots appariés représentent 3 682 tâches et 14 032 839 cellules. Deux passages chronométrés en ordre inverse portent chacun sur 12 lots de la deuxième phase et 24 de la troisième. Douze vérifications numériques indépendantes incluent quatre cas de grande dimension. Seuils sur les différences absolues des pertes de sélection et de prédiction ≤ 0,001 et 0,005. Écarts relatifs maximaux de 2,5 % sur les gradients et 5 % sur la mise à jour, sans changement de masque.

Au plafond de 380 000 cellules, le découpage en plusieurs micro-lots concerne [983 des 31 933 mises à jour restantes](partitions.json), soit 3,08 %. Avant les essais, le choix des lots a été ajusté sur les seules dimensions pour inclure un tel découpage sur 36 lots chronométrés et deux sur quatre cas de grande dimension. Ces quelques cas permettent de vérifier le code mais limitent la précision du gain attribuable au seul découpage.

## Avancement vérifié et budget

**48 067 / 80 000 étapes** vérifiées dans l’export, soit 7 174 052 tâches et 16 823 762 160 cellules. Le calendrier déterministe prévoit 10 320 375 tâches et 27 999 116 703 cellules au terme des 80 000 étapes. Les projections sont issues des seules dimensions des tables.

À la date de la lecture du 2026-12-26 à 14:57:35 UTC, le solde estimé sous le plafond cumulé de 150 unités était de 91,42 unités. Après la réserve de 8 unités, cela laisse 83,42 unités. Le suivi prend la plus prudente des estimations issues de la durée de connexion et des variations du solde corrigées du changement d’abonnement.

## Fichiers de contrôle

[Lots régénérés](../a100-local-inputs.json) · [Calendrier](../stream_check.csv) · [Budget](allowance.json)
