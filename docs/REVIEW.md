# SelectPFN · Choix de présentation et vérification des indications initiales

Le [README](../README.md) répond d’abord à la question de stage. Que permet déjà le prototype et quelles conclusions demandent davantage de calcul ? Le [tableau de traçabilité](NUMBERS.md) donne les fichiers, numéros de ligne, colonnes et calculs de chaque résultat retenu.

## Ce qui était périmé, imprécis ou à nuancer

| Indication initiale | Constat vérifié |
|---|---|
| Deux évaluations à 40 000 étapes pour le tableau 6 | **Périmée à l’échelle du dépôt.** C’est exact pour [l’archive](../CHECKPOINT.md#état-vérifié). Une [évaluation supplémentaire à 1 %](../analysis/gaps/README.md#recompute-from-the-public-repository) a été enregistrée ensuite. Les [lignes 33, 64 et 95](../analysis/gaps/interactions.csv) couvrent chacune 3 000 tests. Sept des neuf entraînements ont atteint la cible. |
| Le modèle GP à 100 000 étapes est en cours | Le [dernier état public](../output/verification/verified_models.csv#L26) indique 93 584 étapes. Il ne prouve pas qu’un calcul tourne encore. Le test à 100 000 n’a pas eu lieu. La ligne GP à 100 000 de la colonne `expanded` est une approximation à 5 000 étapes. |
| Couverture partielle de TabPFN par permutation | **Correct, avec deux protocoles à distinguer.** La [ligne 200 du fichier consolidé](../output/compare/results.csv#L200) contient un seul cas. Les contrôles séparés couvrent [144 cas à un estimateur](../output/verification/panels/importance_pairs.csv#L7), dont [48 à huit estimateurs](../output/verification/panels/permutation_ensemble.csv#L2), tous à 50 variables pour ces 48. La cible de l’article est 1 440. Ces nombres ne s’additionnent pas. |
| Accord sur A–C pour toutes les méthodes proposées | **Accord relatif seulement.** Sur C, le Lasso atteint 0,230 dans l’article et 0,189 ici sur 1 800 cas. Les différences sont plus faibles sur A–C que sur D pour chacune des quatre méthodes. [Tableau 16](../output/compare/results.csv#L1059-L1142) |
| Référence A–C d’environ 0,779 | Correcte comme estimation des points de la figure publiée. L’[intervalle compatible avec les arrondis](../output/verification/panels/main_designs.csv#L27) va de 0,776 à 0,780. Il ne s’agit pas d’une moyenne imprimée ni d’un intervalle de confiance. |
| Puissance de 0,25 pour knockoff+ | Correcte à deux décimales. À trois décimales, 0,25296875 donne **0,253**. Le résultat concerne les copies exactes, 20 variables actives et une cible de 0,200. [Ligne 667](../output/compare/results.csv#L667) |
| Erreur de calibration de 0,0007 et seuil de détection de 197,6 | Arrondis valides. La [valeur brute de calibration](../output/compare/results.csv#L592) vaut environ 0,000673 et le [seuil](../output/compare/results.csv#L525) vaut 197,605 à trois décimales. J’exprime la première en millièmes. |
| Un vingtième des étapes et 16 000 cellules sauf mention contraire | C’est exact pour les 17 variantes du [plan principal réduit](../EXPERIENCES.md#L64). Les essais préliminaires à [4 096 cellules](REPRODUCTION_LOG.md#L222) sont distincts et ne figurent pas dans le README. Les essais suivants à 40 000 et 25 000 étapes conservent le nombre d’étapes de référence pour une variante ou un jalon, avec des lots plus petits. [Calendriers](../METHODOLOGY.md#resource-limited-replication) |
| Sens des colonnes du fichier consolidé | `original` comprend les méthodes de comparaison, dont certaines restent incomplètes. `expanded` indique une grille de test étendue. Elle inclut aussi des mesures de comparaison à échelle de référence. J’ai croisé les effectifs avec les [étapes effectivement atteintes](../output/extended/jobs.csv) et le [bilan des tests](../CHECKPOINT.md). |

Les autres repères numériques concordent à leur précision d’origine. Les écarts d’arrondi ne constituent pas de nouvelles mesures.

## Figures

| Suggestion | Décision | Motif |
|---|---|---|
| 1 · AUPRC de quatre méthodes par scénario | gardée | Elle devient la figure 3. Elle montre que le déplacement sur D existe aussi pour les méthodes de comparaison. |
| 2 · Avantages appariés des tableaux 15 et 20 | gardée | J’ajoute le prototype aux 15 comparaisons. L’avantage sur LinearPFN change de signe entre les deux échelles. |
| 3 · Sélection exacte pour six scénarios et trois tailles | remplacée | La nouvelle figure 1 compare directement article, modèle standard et prototype sur les mêmes critères. C’est la réponse la plus utile pour le stage. Les [18 combinaisons](../output/compare/results.csv#L1221-L1328) restent consultables. |
| 4 · Progression sur cinq jalons, avec et sans D | remplacée | La figure 5 confronte le prototype à TabPFN en simulation et sur les réponses observées. Les [jalons](../output/verification/panels/main_designs.csv) décrivent une seule trajectoire. Le résultat sans D reste dans le texte. |
| 5 · Courbe d’information et deux fréquences d’interactions | remplacée | La figure 4 garde les extrêmes, ajoute la mesure à 1 %, et compare les deux situations directement. La ligne standard a son propre mélange d’entraînement. |
| 6 · Sensibilité à 64 autres réseaux générateurs | gardée | Cette figure documente le mécanisme proposé en 4.1 avec le modèle fixé. Elle sépare les 72 cas du contrôle des 1 800 cas publiés pour D. |

## Expériences et échelles

L’échelle se rapporte au protocole effectivement utilisé. Le nombre de tests indique séparément la couverture. Les références aux tableaux suivent la numérotation de l’article.

| Proposition | Décision | Échelle et justification |
|---|---|---|
| Standard, graine 0, durée et matériel | gardée | Full. Le [journal](../output/verification/colab-main-0-paper-80000.json) confirme 80 000 étapes, 350 000 cellules visées, 10 320 375 tâches, environ 17,6 heures sur A100, T4 puis L4. La [durée publiée](REPRODUCTION_LOG.md#L217) concerne une RTX 4090. |
| Tableaux 1, 15, 16 · sélection | gardée | Full pour les 7 200 tests et 12 comparaisons communes. Reduced pour le prototype testé sur ces mêmes cas. |
| Permutation TabPFN | remplacée | Deux lignes distinguent les huit estimateurs sur 48 cas (Full) du seul estimateur sur 144 (Reduced). |
| Tableaux 3 et 20 · 20 variables | gardée | Full pour 2 400 tests et les trois comparaisons appariées entièrement disponibles du tableau 20. |
| SHAP de TabPFN | gardée | Full pour la méthode à huit estimateurs. La couverture reste de 48 sur 960. |
| Tableaux 4, 18 et 19 | gardée | Full. La sélection et la prédiction utilisent les mêmes 9 720 cas, présentés séparément. |
| Tableau 6 · standard | gardée | Full. Les 30 situations comptent chacune 100 tests. |
| Tableaux 8 et 17 | gardée | Full. Les dix groupes observables et les probabilités regroupées proviennent de 10 000 tâches. |
| Tableau 9 | gardée | Full pour le standard. La comparaison avec TabPFN ne retient que 2 160 des 7 200 jeux. |
| Tableau 12 | gardée | Full. La réponse simulée permet de connaître les variables utiles sur 1 400 jeux. |
| Tableau 13 | gardée | Full. Les 350 découpages mesurent la prédiction sur des réponses observées. |
| SelectPFN-L à 6 000 étapes | gardée | Reduced. Un essai à 6 000 étapes ne permet pas de conclure sur les 120 000 étapes de l’article. |
| Graines 1 et 2 à 4 000 étapes | gardée | Reduced. Je les compare à la graine 0 au même nombre d’étapes. |
| Tableau 5 · suppression des interactions seules | remplacée | Reduced à 4 000 étapes. L’[ablation](../METHODOLOGY.md#prior-and-training) change aussi les effets faibles et les effets principaux. |
| Tableau 10 · knockoff+ à 3 000 étapes | gardée | Reduced. Deux constructions sur les mêmes 4 800 jeux. Le résultat principal porte sur les 1 600 grands supports avec copies exactes. |
| Tableau 6 · neuf réseaux à 2 000 étapes | gardée | Reduced. Ils couvrent les neuf combinaisons de poids et de graine de l’article. |
| Tableau 6 · neuf variantes visées à 40 000 étapes | remplacée | Reduced. Sept entraînements terminés et trois évaluations vérifiées, dont une postérieure à l’archive. |
| Tableau 7 · étape 25 000 | gardée | Reduced pour l’entraînement à petits lots. La référence bayésienne repose sur l’énumération exacte. |
| Tableau 7 · étape 100 000 | remplacée | Not run pour le test final. Le dernier compte public est inférieur à la cible. |

J’ai ajouté les corrections de Holm complètes (Not run, seules des bornes existent), les variantes GP courtes et le test d’échange de colonnes (Reduced), les références des tableaux 7 et 10, le contrôle du générateur et l’exemple bayésien (Full pour la taille de ces tests). L’exemple utilise une [grille reconstruite](../METHODOLOGY.md#exact-posterior-and-prior-weight-studies). Les [lignes sources](NUMBERS.md#interpretation-training-and-tests) justifient chaque classement.

## Repères chiffrés

Les valeurs ci-dessous suivent l’ordre article puis reproduction. Les nombres de lignes renvoient à [results.csv](../output/compare/results.csv). Les colonnes et effectifs figurent dans [NUMBERS.md](NUMBERS.md).

| Repère | Décision | Raison |
|---|---|---|
| Tableau 1 · AUPRC, 0,754 et 0,797 | gardée | Ligne 3. Le même test du prototype donne 0,612. |
| Tableau 1 · fausses découvertes, 0,070 et 0,072 | gardée | Ligne 12, figure 1. Le rappel permet d’interpréter cette proportion. |
| Tableau 1 · sélection exacte, 0,192 et 0,245 | gardée | Ligne 15. C’est le contraste le plus lisible avec les 0,008 du prototype. |
| Tableau 3 · AUPRC, 0,916 et 0,933 | gardée | Ligne 291. Elle montre le cas à 20 variables. |
| Tableau 20 · avantage sur LinearPFN, +0,050 et +0,050 | gardée | Ligne 1420. Le prototype donne −0,050. |
| Tableau 6 · détection, 0,970 et 0,955 | gardée | Ligne 529, figure 4. Il s’agit de 191 détections individuelles sur 200 dans 100 jeux. |
| Tableau 6 · seuil à 50 %, 249,000 et 197,605 | écartée | Ligne 525. Le seuil suppose un ajustement sur l’indice d’information. La détection observée répond plus directement à la question. |
| Tableau 8 · erreur moyenne de calibration | remplacée | Ligne 592. Le passage aux millièmes, 0,500 et 0,673, évite deux valeurs arrondies identiques. |
| Tableau 8 · dix groupes dans la tolérance de 0,050 | gardée | Ligne 595. C’est le contrôle de calibration le plus simple à lire. |
| Tableau 9 · rapport à TabPFN, 0,946 et 0,951 | gardée | Ligne 602. Les 2 160 paires disponibles suffisent à montrer le sens de la comparaison. |
| Tableau 9 · sélection au seuil contre variables connues, 1,087 et 1,089 | écartée | Ligne 608. La référence compare deux versions du même prédicteur et répond à une autre question. |
| Tableau 12 · AUPRC, 0,517 et 0,566 | gardée | Ligne 730. La vérité est connue malgré les entrées réelles. |
| Tableau 13 · rapport à TabPFN, 1,325 et 1,227 | gardée | Ligne 831. Le sens de la comparaison diffère du test simulé. |
| Tableau 6 · ω de 0 à 0,300, 800 lignes et SNR 5 | gardée | Lignes 452 et 501. À la graine 0, la détection passe de 0,010 à 0,890 dans l’article et de 0,005 à 0,100 ici. |
| Tableau 7 · erreur, 0,047 et 0,150 | gardée | Ligne 546. Elle mesure les probabilités individuelles face au calcul exact. |
| Tableau 10 · puissance, 0,640 et 0,253 | gardée | Ligne 667. Le classement face au Lasso change. |

## Choix des écarts

J’ai classé les écarts selon ce qu’ils changent pour l’interprétation du prototype. Une différence d’AUPRC et une différence de puissance n’ont pas la même unité scientifique.

| Proposition | Décision | Motif |
|---|---|---|
| Poids du réseau générateur de D | gardée | Premier point. Il affecte la moyenne principale et peut être testé en gardant SelectPFN fixe. Le tirage de l’auteur reste inconnu. |
| Écart résiduel sur A–C | remplacée | Une phrase sous la figure 3 suffit. Le résidu existe, mais aucun contrôle n’identifie une cause. |
| Méthodes de comparaison réimplémentées | gardée | Le cas Group-MCP permet de comparer deux choix de réglages sur les mêmes 48 jeux. |
| Expériences à échelle réduite | remplacée | Trois écarts distincts concernent les interactions, la puissance de knockoff+ et les probabilités bayésiennes. Les mécanismes et les vérifications utiles diffèrent. |
| Détails non spécifiés | écartée | Une liste générale n’établirait aucune cause. Les poids de D et les réglages de Group-MCP sont traités là où ils comptent. Les autres hypothèses figurent dans la [méthodologie](../METHODOLOGY.md). |

### Autres écarts non développés dans le README

- **Sélection selon le nombre de lignes** · Le cas D à 800 lignes, 0,230 contre 0,617 sur 540 jeux, recoupe le contrôle plus direct du générateur. [Tableau 18](../output/compare/results.csv#L1287)
- **Effet de la taille du réseau et des graines** · Les variantes correspondantes n’ont pas leur entraînement de référence. La durée et l’architecture changent ensemble pour SelectPFN-L. [Comparaison](../EXPERIENCES.md#tableaux-1-à-3-et-15--quel-gain-mesure-t-on-avec-le-grand-réseau-)
- **Ablation du tableau 5** · Plusieurs composantes du mélange changent ensemble. Le balayage du tableau 6 aide davantage à interpréter le rôle des interactions. [Détail](../METHODOLOGY.md#table-6-training-plan)
- **Composition des tâches de calibration** · Les [repondérations](../analysis/gaps/calibration.csv) sont exploratoires. Elles ne doivent pas se substituer à la valeur de départ.
- **Autres méthodes, réglages et tests de significativité** · Les essais GP-ARD, DART, réseau bayésien et les [bornes de Holm](../output/verification/holm-80000/README.md) apportent des précisions techniques. Group-MCP suffit pour illustrer la sensibilité aux implémentations.
- **Prédiction et données réelles** · La concentration de l’erreur sur [Tecator](../analysis/gaps/real_prediction.csv#L15) décrit notre propre résultat. Elle ne répartit pas l’écart entre les deux études. Le lien avec le bruit et les variables connues reste documenté au [tableau 19](../output/compare/results.csv#L1329-L1418).
- **Précision numérique, intégration de la courbe, temps de calcul et expérience bayésienne simplifiée** · Les [contrôles numériques](../analysis/gaps/integration.csv) et les [choix d’implémentation](../METHODOLOGY.md) ont une portée plus étroite. Les matériels diffèrent et certains paramètres de simulation ont été reconstruits.

## Sources proposées

| Source | Décision | Raison |
|---|---|---|
| [results.csv](../output/compare/results.csv) | gardée | Comparaison principale. Les colonnes de valeur et d’effectif sont vérifiées conjointement. |
| [main_designs.csv](../output/verification/panels/main_designs.csv) | gardée | Estimation A–C des points publiés et score final. |
| [main_intervals.csv](../output/verification/panels/main_intervals.csv) | écartée | Les intervalles des moyennes seules ne couvrent pas de nouveaux tirages du générateur. Les intervalles appariés sont plus utiles. |
| [standard_pairs.csv](../output/verification/panels/standard_pairs.csv) | gardée | Vérification indépendante des effets et bornes de la figure 2. |
| [standard_support.csv](../output/verification/panels/standard_support.csv) | gardée | Nombre de cas de récupération exacte. Les détails par taille restent dans cet export. |
| [standard_sweep.csv](../output/verification/panels/standard_sweep.csv) | gardée | Vérification des dénominateurs et des deux variables d’interaction. |
| [table9_estimates.csv](../output/verification/panels/table9_estimates.csv) | gardée | Même nombre de répétitions et de paires pour les deux modèles face à TabPFN. |
| [final_reliability.csv](../output/verification/panels/final_reliability.csv) | remplacée | Les [groupes observables](../output/verification/panels/final_calibration_strata.csv) mesurent la tolérance. Les classes de largeur fixe de la figure publiée répondent à une autre question. |
| [design_D_by_weight.csv](../output/verification/panels/design_D_by_weight.csv) | gardée | Un point par tirage, en gardant la graine 0 séparée. |
| [design_D_sensitivity.csv](../output/verification/panels/design_D_sensitivity.csv) | gardée | Contrôle du nombre de tirages, de la moyenne et du rang du tirage initial. |
| [design_D_recovery.csv](../output/verification/panels/design_D_recovery.csv) | écartée | Le contrôle principal porte sur l’AUPRC. Cet export porte sur la sélection exacte. |
| [omega_conditions.csv](../output/omega-compact/omega_conditions.csv) | gardée | Vérification des deux extrêmes à graine fixée. |
| [omega_pooled.csv](../output/omega-compact/omega_pooled.csv) | remplacée | Les [résultats par situation](../analysis/gaps/interactions.csv) distinguent taille et bruit et incluent la mesure ultérieure à 1 %. |
| [Journal du standard](../output/verification/colab-main-0-paper-80000.json) | gardée | La durée provient du compteur en secondes et le matériel de l’historique des sessions. |
| [targets.csv](../reference/targets.csv) | gardée | Contrôle des 1 465 entrées publiées et de leurs identifiants. |
| [CHECKPOINT.md](../CHECKPOINT.md) | gardée | État daté des entraînements, complété par les [compteurs](../output/verification/verified_models.csv) et le résultat postérieur à l’archive. |
| [Sources and unresolved details](../METHODOLOGY.md#sources-and-unresolved-details) | gardée | Le périmètre des sources publiques est daté. Les sections sur les jeux appariés et les réglages précisent les hypothèses pertinentes. |

[Sources de chaque chiffre](NUMBERS.md) · [Retour au README](../README.md)
