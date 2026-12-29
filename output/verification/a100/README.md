# SelectPFN sur L4

**Gain de débit de 13,6 %** sur les deux fenêtres de validation réunies. Cela correspond à 12,0 % de temps en moins pour le même nombre de mises à jour sur ces fenêtres.

Le réglage retenu pour le modèle principal associe « Conservation de davantage d’activations » à 5 processus de chargement et jusqu’à 2 lots préparés à l’avance par processus.

## Protocole et mesures de contrôle

Le modèle principal repart de la sauvegarde vérifiée à 48 067 étapes, avec l’état d’AdamW et sa courbe de taux d’apprentissage. La référence emploie PyTorch, la précision mixte BF16, AdamW fusionné, cinq processus et deux lots anticipés par processus. Le modèle a six couches et une largeur de 128. Il vise 350 000 cellules par mise à jour, avec le tirage des tables en ligne, le sous-échantillonnage du modèle et l’écrêtage du gradient à 1. La limite de découpage en micro-lots change uniquement la répartition du calcul d’une mise à jour. Le plan suit la section sur l’entraînement de [SelectPFN, version 1](https://arxiv.org/abs/2610.21950v1).

Les étapes 1 à 36 662 ont utilisé une A100 en BF16, puis les étapes 36 663 à 48 067 un T4 en FP16. Les essais temporaires repartent du même point et sont écartés de la trajectoire. Le modèle à lots réduits de 16 000 cellules reste une expérience distincte.

Les 40 lots appariés représentent 3 682 tâches et 14 032 839 cellules. Deux passages chronométrés en ordre inverse portent chacun sur 12 lots de la deuxième phase et 24 de la troisième. Douze vérifications numériques indépendantes incluent quatre cas de grande dimension. Seuils sur les différences absolues des pertes de sélection et de prédiction ≤ 0,001 et 0,005. Écarts relatifs maximaux de 2,5 % sur les gradients et 5 % sur la mise à jour, sans changement de masque.

Au plafond de 380 000 cellules, le découpage en plusieurs micro-lots concerne [983 des 31 933 mises à jour restantes](partitions.json), soit 3,08 %. Avant les essais, le choix des lots a été ajusté sur les seules dimensions pour inclure un tel découpage sur 36 lots chronométrés et deux sur quatre cas de grande dimension. Ces quelques cas permettent de vérifier le code mais limitent la précision du gain attribuable au seul découpage.

GPU NVIDIA L4 de 23,7 Go. PyTorch 2.14.1+cu130, CUDA 13.0. Le contrôle répété du réglage de référence satisfait les seuils numériques. Les variantes partagent 40 empreintes de lots sur cette machine. La régénération sur le Mac en retrouve 19 à l’octet près. Les empreintes portent uniquement sur les données générées pour cette reproduction.

Comparaison Mac et Colab sur 3 682 tâches simulées. Les étiquettes de pertinence coïncident pour les 91 893 variables. Les masques imposés et les tirages de sous-ensembles coïncident. Les 14 032 839 valeurs des variables explicatives sont identiques à l’octet près. Pour les réponses, 737 valeurs sur 637 549 diffèrent avec un écart absolu maximal de 4,77e-07. [Détail par lot et par composante](input-parity.json)

## Temps de calcul des mises à jour

Le chronométrage couvre le transfert des tenseurs, les deux passes du modèle, les gradients et AdamW. Il exclut la création des tâches sur CPU. Le débit relatif vaut le temps de référence divisé par le temps de la variante, pour les mêmes lots. Les bornes à 95 % proviennent de 5 000 rééchantillonnages appariés des 36 lots, en gardant ensemble les deux passages. Elles ne mesurent pas la variabilité entre machines.

| Variante | Étapes/h | Débit relatif | Bornes à 95 % | Pic en Go | Masques modifiés¹ | Critères numériques |
|---|---:|---:|---:|---:|---:|---|
| PyTorch automatique | 3 209 | ×1,000 | 1,000 – 1,000 | 10,36 | 0 | Oui |
| Conservation de davantage d’activations | 3 619 | ×1,128 | 1,100 – 1,155 | 17,78 | 0 | Oui |
| FlashAttention sans masque | 3 203 | ×0,998 | 0,998 – 0,999 | 10,36 | 0 | Oui |
| Attention économe si longueur ≤ 64 | 3 513 | ×1,095 | 1,072 – 1,116 | 10,36 | 1 | Non |
| LayerNorm sans promotion automatique | — | — | — | — | — | Essai incomplet |
| Micro-lot plafonné à 520 000 | 3 186 | ×0,993 | 0,982 – 0,998 | 10,36 | 0 | Non |
| Suppression d’une copie du contexte | 3 201 | ×0,997 | 0,997 – 0,998 | 10,36 | 0 | Oui |
| Compilation du MLP | 3 399 | ×1,059 | 1,055 – 1,063 | 9,99 | 0 | Non |

¹ Nombre maximal de décisions différentes pour un même lot par rapport à la référence. La sélection exige aussi un gain global d’au moins 3 %, un gain sur chacun des passages, aucune baisse en troisième phase, au plus 5 % de baisse en deuxième phase et un pic inférieur à 90 % de la mémoire du GPU. La variante retenue pour la validation est « Conservation de davantage d’activations ».

## Entraînement avec le chargement des données

Les deux fenêtres utilisent 48 et 64 mises à jour après 13 étapes d’amorçage chacune. Elles partent de copies du même modèle à l’étape 48 067. Les compteurs, les taux d’apprentissage et la chronologie des lots sont contrôlés. L’adoption d’un changement exige au moins 2,5 % de gain global et un gain dans les deux fenêtres. Les écarts des pertes doivent rester sous 0,002 et 0,01 et la distance finale aux poids de référence doit rester inférieure ou égale à 8 % de la distance parcourue par la référence.

| Variante | Processus | Anticipation | Étapes/h | Attente des données | Écart relatif des poids | Fenêtres validées |
|---|---:|---:|---:|---:|---:|---|
| PyTorch automatique | 5 | 2 | 2 583 | 0,0 % | 0,000 % | Oui |
| **Conservation de davantage d’activations** | 5 | 2 | 2 935 | 0,0 % | 6,850 % | Oui |
| Conservation de davantage d’activations | 8 | 2 | 2 934 | 0,0 % | 6,601 % | Oui |
| Conservation de davantage d’activations | 5 | 8 | 2 932 | 0,0 % | 8,790 % | Non |
| Conservation de davantage d’activations | 8 | 8 | 2 932 | 0,0 % | 7,903 % | Oui |

Ces mesures de bout en bout concernent la deuxième phase. Le coût par étape peut changer à partir de la 53 335ᵉ, où les tables peuvent avoir jusqu’à 500 colonnes. Les calculs sur des lots isolés de troisième phase ne remplacent pas la mesure sur la trajectoire.

## Avancement vérifié et budget

**80 000 / 80 000 étapes** vérifiées dans l’export, soit 10 320 375 tâches et 27 999 116 703 cellules. Le calendrier déterministe prévoit 10 320 375 tâches et 27 999 116 703 cellules au terme des 80 000 étapes. Les projections sont issues des seules dimensions des tables.

Les 31 933 nouvelles étapes exportées ont pris 8,92 h d’entraînement mesuré, soit 3 579 étapes/h en incluant les attentes de chargement. Le temps de connexion supplémentaire est comptabilisé dans le suivi des unités.

À la date de la lecture du 2026-12-29 à 07:05:33 UTC, le solde estimé sous le plafond cumulé de 150 unités était de 50,23 unités. Après la réserve de 8 unités, cela laisse 42,23 unités. Le suivi prend la plus prudente des estimations issues de la durée de connexion et des variations du solde corrigées du changement d’abonnement.

## Fichiers de contrôle

[Lots régénérés](../a100-local-inputs.json) · [Calendrier](../stream_check.csv) · [Budget](allowance.json) · [Temps et écarts](measures.csv) · [Analyse](audit.json) · [Mesures brutes](SelectPFN-L4-paired-48067.json) · [Validation des réglages](pipeline.csv) · [Journaux des essais](SelectPFN-L4-validation-48067.json)
