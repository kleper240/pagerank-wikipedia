# PageRank et PageRank personnalisé sur Wikipedia (PySpark DataFrame, Dataproc)

**Auteur : Marius Mabulu et Amos Gandonou**
Cours *Large Scale Data Management*, 2026-2027.

PageRank (PR) et PageRank personnalisé depuis **Nantes** (PPR) sur le graphe des liens
de Wikipedia anglais au 1er mars 2018 (WikiLinkGraphs) : **13 685 337 pages,
163 380 007 liens**. Le code utilise uniquement les DataFrame PySpark (pas de RDD,
pas de GraphFrames). Il tourne sur Google Cloud Dataproc avec 2, 4 et 6 workers.

**En résumé**
- Centre de Wikipedia : **United States** (PR = 1,41·10⁻³, deux fois plus que le 2ᵉ).
- Wikipedia vue de Nantes, une fois le poids global retiré (PPR/PR) : les ducs de
  Bretagne, la guerre de Succession de Bretagne, Jean-Marc Ayrault, l'aéroport
  Nantes-Atlantique, la Loire-Atlantique.
- **Un seul shuffle par itération** (co-partitionnement liens/rangs), lignée coupée
  par `localCheckpoint()`, et AQE désactivée parce qu'elle casse le co-partitionnement.
- Temps par itération : 67,5 s → 24,8 s → 15,3 s (PR, 2 → 4 → 6 workers). L'accélération
  est **super-linéaire** sur les itérations.
- Bonus 2008 : même centre (*United States*), mais un voisinage de Nantes plus pauvre et plus
  bruité qu'en 2018.
- Coût Google Cloud : **3,05 $** pour les expériences 2018 (facturation), plus environ 1,5 $
  estimés pour le bonus 2008.

---

## Organisation du dépôt

| Fichier | Rôle |
|---|---|
| `prepare.py` | conversion `.gz` → Parquet (`edges`, `titles`, échantillon 10 %) |
| `pagerank_v3.py` | **l'implantation finale** : PR et PPR co-partitionnés |
| `run_pagerank.py` | le job Dataproc : PR, PPR, top 20, temps, plan → bucket |
| `analyse.py` | analyse des résultats (graphe, PR contre liens reçus, seuils PPR/PR) |
| `graphique_temps.py` | produit `preuves/temps.png` à partir des `metrics.json` |
| `graphique_2008.py` | produit `preuves/evolution_2008_2018.png` (bonus) |
| `test_networkx_v3.py` | validation contre `networkx.pagerank` |
| `demos/pagerank_v1.py` | démonstration : sans coupure de la lignée |
| `demos/pagerank_v2.py`, `demos/plan_v2.py`, `demos/test_networkx.py` | démonstration : sans co-partitionnement (3 shuffles) |
| `demos/plan_aqe.py` | démonstration : l'AQE casse le co-partitionnement |
| `preuves/` | sorties brutes des exécutions, plans, CSV d'analyse, graphique |

---

## Méthode

### Formule

À chaque itération : `r(p) ← (1−d)·v(p) + d·( Σ_{u→p} r(u)/deg(u) + v(p)·D )`, avec
d = 0,85, deg(u) le nombre de liens sortants de u, et D la somme des rangs des pages
sans lien sortant. Le terme D redistribue le rang qui « fuirait » par ces impasses selon
v. On part de r = v et on fait 20 itérations.
- PR : v(p) = 1/N pour toute page (N = pages sources **et** cibles).
- PPR : v(Nantes = 67453) = 1, et 0 partout ailleurs.

La somme des rangs vaut **1,000000 à chaque itération**, dans toutes les exécutions
(voir `preuves/sortie_full-*.txt`).

### Validation

- Sur le graphe à 4 pages du cours, la 1ʳᵉ itération donne exactement le calcul à la main
  (0,4625 / 0,25 / 0,14375 / 0,14375).
- Sur un graphe aléatoire de 60 pages avec 9 impasses, on compare à `networkx.pagerank`
  (avec `personalization` pour le PPR). L'écart maximal est de **2·10⁻¹²** après
  100 itérations (précision machine), en PR comme en PPR. Après 20 itérations, il reste un
  écart de 1,4·10⁻⁸ (PR) et 3,5·10⁻⁶ (PPR) : le PPR converge plus lentement.

### Préparation des données : le piège du `.gz`

Un fichier gzip ne peut pas être découpé. Spark le lit **en une seule partition, donc sur un
seul cœur** (`getNumPartitions() = 1`, mesuré). On paie cette lecture **une seule fois** :
`prepare.py` lit le `.gz` avec un schéma explicite (`sep="\t"`, `header=True`, guillemets
désactivés), puis le réécrit en **Parquet découpé en 64 fichiers**. Tous les calculs lisent
ensuite le Parquet en parallèle.

| Opération (cluster 2 workers, disques standard) | Partitions | Temps |
|---|---|---|
| lecture du `.gz` + écriture Parquet | 1 | 2 501 s |
| lecture du Parquet + écriture de `edges` | 64 | 68 s |

Pour le calcul, on ne garde que des entiers : `edges(src, dst)`. Les titres sont dans une
table séparée `titles(id, title)`, jointe seulement pour l'affichage final.

---

## 1. Top 20 du PageRank : le centre de Wikipedia

| # | Page | PR | Liens reçus |
|---|---|---|---|
| 1 | **United States** | 1,415·10⁻³ | 332 557 |
| 2 | World War II | 6,55·10⁻⁴ | 124 806 |
| 3 | United Kingdom | 6,19·10⁻⁴ | 107 507 |
| 4 | Germany | 5,58·10⁻⁴ | 121 705 |
| 5 | The New York Times | 5,27·10⁻⁴ | 77 940 |
| 6 | Association football | 5,26·10⁻⁴ | 146 836 |
| 7 | List of sovereign states | 5,24·10⁻⁴ | 93 351 |
| 8 | Race and ethnicity in the United States Census | 5,00·10⁻⁴ | **902** |
| 9 | India | 4,92·10⁻⁴ | 126 107 |
| 10 | Canada | 4,69·10⁻⁴ | 115 779 |
| 11 | New York City | 4,43·10⁻⁴ | 107 831 |
| 12 | Animal | 4,12·10⁻⁴ | 164 549 |
| 13 | Catholic Church | 4,09·10⁻⁴ | 19 406 |
| 14 | China | 4,06·10⁻⁴ | 63 295 |
| 15 | Australia | 3,97·10⁻⁴ | 93 683 |
| 16 | Italy | 3,88·10⁻⁴ | 91 317 |
| 17 | London | 3,85·10⁻⁴ | 97 361 |
| 18 | Japan | 3,83·10⁻⁴ | 87 523 |
| 19 | Russia | 3,80·10⁻⁴ | 70 148 |
| 20 | England | 3,80·10⁻⁴ | 105 130 |

**L'entité au centre de Wikipedia est _United States_**, avec un rang plus de deux fois
supérieur au 2ᵉ. Le top est dominé par des pays, la Seconde Guerre mondiale et de grandes
villes. Pour donner l'ordre de grandeur, le rang moyen d'une page est 1/N = 7,3·10⁻⁸.

**PageRank n'est pas un simple comptage des liens reçus** (`preuves/analyse/B_*`) :
- *Arthropod* (122 742 liens reçus) et *Insect* (118 628) sont parmi les pages les plus
  citées, mais absentes du top 20 PR. Leurs liens viennent surtout d'articles d'espèces,
  qui ont eux-mêmes un rang très faible.
- À l'inverse, *Race and ethnicity in the United States Census* est 8ᵉ avec seulement
  **902** liens reçus, et *Catholic Church* 13ᵉ avec 19 406. Leurs liens viennent donc de
  pages au rang élevé et/ou avec peu de liens sortants (non vérifié en détail).

Un lien vaut le rang de la page qui le donne, divisé par son nombre de liens sortants.
La présence de *The New York Times* (5ᵉ) montre aussi que PageRank mesure la **structure
des liens** (ici, la citation massive d'une source), et non l'importance réelle d'un sujet.

---

## 2. Wikipedia vue depuis Nantes : PPR et PPR/PR

### Top 20 du PPR depuis Nantes

| # | Page | PPR | PR |
|---|---|---|---|
| 1 | Nantes | 0,1522 | 1,08·10⁻⁵ |
| 2 | Departments of France | 1,91·10⁻³ | 2,04·10⁻⁴ |
| 3 | Communes of France | 1,69·10⁻³ | 1,94·10⁻⁴ |
| 4 | Paris | 1,22·10⁻³ | 2,58·10⁻⁴ |
| 5 | World War II | 1,06·10⁻³ | 6,55·10⁻⁴ |
| 6 | Loire-Atlantique | 1,05·10⁻³ | 3,42·10⁻⁶ |
| 7 | Loire | 1,04·10⁻³ | 8,84·10⁻⁶ |
| 8 | United States | 1,04·10⁻³ | 1,41·10⁻³ |
| 9 | Brittany | 8,42·10⁻⁴ | 2,27·10⁻⁵ |
| 10 | Pays de la Loire | 8,36·10⁻⁴ | 7,27·10⁻⁶ |
| 11 | Germany | 8,25·10⁻⁴ | 5,58·10⁻⁴ |
| 12 | United Kingdom | 8,07·10⁻⁴ | 6,19·10⁻⁴ |
| 13 | Communes of the Loire-Atlantique department | 7,65·10⁻⁴ | 1,19·10⁻⁶ |
| 14 | Prefectures in France | 7,19·10⁻⁴ | 1,22·10⁻⁵ |
| 15 | Italy | 6,89·10⁻⁴ | 3,88·10⁻⁴ |
| 16 | Marseille | 6,81·10⁻⁴ | 3,24·10⁻⁵ |
| 17 | Latin | 6,65·10⁻⁴ | 3,10·10⁻⁴ |
| 18 | Nantes Metropolis | 6,44·10⁻⁴ | 2,66·10⁻⁷ |
| 19 | French Revolution | 6,38·10⁻⁴ | 8,15·10⁻⁵ |
| 20 | Spain | 5,99·10⁻⁴ | 3,05·10⁻⁴ |

Nantes garde 15 % du rang : le surfeur y revient à chaque téléportation. Le reste mélange le
**voisinage géographique** (Loire-Atlantique, Loire, Bretagne, Pays de la Loire) et des
**pages centrales de tout Wikipedia** (United States, World War II, Germany, Italy…), qui
remontent depuis n'importe quel point de départ. C'est le biais annoncé par l'énoncé.

### Top 20 du rapport PPR/PR

**Critère retenu : Nantes exclue, PPR ≥ 1/N et PR ≥ 10/N** (1/N = 7,31·10⁻⁸).
- **PPR ≥ 1/N**, comme le demande l'énoncé : on écarte les pages que le surfeur parti de
  Nantes visite moins qu'une page moyenne. Pour elles, le rapport ne mesure pas un lien
  avec Nantes.
- **PR ≥ 10/N**, ajouté parce que le seuil sur le PPR **ne suffit pas sur ces données**.
  Sans seuil sur le PR, le haut du classement est occupé par des pages au PR minimal
  (≈ 2,7·10⁻⁸, presque la part de téléportation 0,15/N) mais au PPR élevé (≈ 2,2·10⁻⁴,
  soit 0,85 × PPR(Nantes) / 585 liens). Ce sont des pages qui ne reçoivent qu'un seul lien,
  celui de Nantes. Plusieurs d'entre elles (*Château des Ducs de Bretagne*,
  *Ile de Nantes*, *Brittany (region)*) ont exactement **1 lien sortant et 1 lien
  entrant** : elles ressemblent à des **pages de redirection dont le lien depuis Nantes n'a
  pas été résolu** (l'article réel s'appelle « Château des ducs de Bretagne »). Leur PPR
  élevé fait qu'aucun seuil raisonnable sur le PPR ne les élimine.
- Pourquoi **10/N** : on a comparé les seuils 0, 1/N, 10/N et 100/N sur le PR
  (`preuves/analyse/C_top20_ratio_seuil_*`).

| Seuil PR | Candidates | Haut du classement |
|---|---|---|
| 0 | 13,7 M | artefacts (redirections non résolues) |
| 1/N | 1,65 M | très nantais mais confidentiel (Bouguenais, Petit-Beurre, Musée Dobrée) |
| **10/N** | **158 417** | **nantais et notable** (voir ci-dessous) |
| 100/N | 10 581 | « France de l'Ouest » plus que Nantes (Loire, Rennes, Caen, SNCF) |

10/N est le compromis : il retire les artefacts et les pages confidentielles, mais le
classement parle encore de Nantes plutôt que de la France en général.

| # | Page | PPR/PR | PPR | PR |
|---|---|---|---|---|
| 1 | Communes of the Loire-Atlantique department | 644 | 7,65·10⁻⁴ | 1,19·10⁻⁶ |
| 2 | John V, Duke of Brittany | 349 | 2,68·10⁻⁴ | 7,67·10⁻⁷ |
| 3 | War of the Breton Succession | 348 | 2,55·10⁻⁴ | 7,34·10⁻⁷ |
| 4 | Georges Brassens | 320 | 2,43·10⁻⁴ | 7,61·10⁻⁷ |
| 5 | Jean-Marc Ayrault | 312 | 2,39·10⁻⁴ | 7,67·10⁻⁷ |
| 6 | Loire-Atlantique | 306 | 1,05·10⁻³ | 3,42·10⁻⁶ |
| 7 | Francis II, Duke of Brittany | 305 | 2,74·10⁻⁴ | 8,99·10⁻⁷ |
| 8 | Grand'Anse (department) | 300 | 2,46·10⁻⁴ | 8,19·10⁻⁷ |
| 9 | Housing project | 296 | 2,22·10⁻⁴ | 7,49·10⁻⁷ |
| 10 | 2017 World Men's Handball Championship | 296 | 2,33·10⁻⁴ | 7,88·10⁻⁷ |
| 11 | Nantes Atlantique Airport | 294 | 3,23·10⁻⁴ | 1,10·10⁻⁶ |
| 12 | Germanic Wars | 286 | 2,23·10⁻⁴ | 7,81·10⁻⁷ |
| 13 | Cholet | 282 | 2,82·10⁻⁴ | 9,98·10⁻⁷ |
| 14 | Loire (river) | 281 | 2,47·10⁻⁴ | 8,82·10⁻⁷ |
| 15 | Parisii (Gaul) | 280 | 2,27·10⁻⁴ | 8,12·10⁻⁷ |
| 16 | Bocage | 269 | 2,33·10⁻⁴ | 8,69·10⁻⁷ |
| 17 | French Forces of the Interior | 266 | 2,39·10⁻⁴ | 8,96·10⁻⁷ |
| 18 | Land and water hemispheres | 265 | 2,23·10⁻⁴ | 8,41·10⁻⁷ |
| 19 | Préfecture | 264 | 2,26·10⁻⁴ | 8,58·10⁻⁷ |
| 20 | Loire River | 261 | 4,54·10⁻⁴ | 1,74·10⁻⁶ |

### Différences entre les deux classements

- Le **PPR brut** répond à « où va-t-on depuis Nantes ? ». Il est dominé par les grandes
  pages (pays, Paris, Seconde Guerre mondiale), qu'on atteint depuis n'importe où.
- Le **rapport PPR/PR** répond à « qu'est-ce qui est **plus** visité depuis Nantes que
  d'habitude ? ». Les pages globales disparaissent (leur rapport est proche de 1), et il
  reste l'**histoire bretonne** (ducs, guerre de Succession), la **vie locale** (maire,
  aéroport, département, villes voisines comme Cholet) et la **géographie** (Loire, bocage).
- Limites : le rapport reste une mesure de structure de liens. Certaines pages y figurent
  probablement parce qu'elles sont liées depuis une page elle-même liée à Nantes, sans
  rapport thématique évident (*Grand'Anse (department)*, un département d'Haïti ;
  *Housing project*). On note aussi les doublons *Loire (river)* / *Loire River*.

---

## 3. Temps d'exécution

**Matériel identique pour les trois configurations** : Dataproc image 2.2 (Spark 3.5),
1 master + 2, 4 ou 6 workers **n2-standard-4** (4 vCPU, 16 Go), disques **pd-balanced
80 Go**, région europe-west1. Même code, mêmes données, **P = 48 partitions** dans tous
les cas (2 tâches par cœur pour le plus gros cluster, 24 cœurs).

« Préparation » = lecture du Parquet, calcul des degrés, découpage et co-partitionnement
des liens et des rangs (avec `localCheckpoint`), calcul de N. « Itération » = temps moyen
d'une des 20 itérations (calcul de D compris, vérification de la somme exclue).

| Workers | PR préparation | PR itération | PPR préparation | PPR itération |
|---|---|---|---|---|
| 2 | 280 s | 67,5 s | 240 s | 66,4 s |
| 4 | 144 s | 24,8 s | 115 s | 18,9 s |
| 6 | 115 s | 15,3 s | 81 s | 11,8 s |

![Temps par itération et accélération](preuves/temps.png)

**Analyse**
- **Les itérations accélèrent plus vite que le nombre de machines** (super-linéaire) :
  ×2,7 (PR) et ×3,5 (PPR) avec 4 workers, ×4,4 et ×5,6 avec 6 workers, pour un idéal de ×2
  et ×3. **Hypothèse** (cohérente avec les mesures, mais pas prouvée) : avec 2 workers, la
  mémoire était saturée (85 % de mémoire physique utilisée, vu dans YARN), et une partie
  des liens gardés et des données de shuffle débordait sur disque (`MEMORY_AND_DISK`).
  Avec 4 workers, la mémoire totale double et tout tient en RAM. Entre 4 et 6 workers, le
  gain redevient proche du linéaire (×1,6 pour un idéal de ×1,5).
- **La préparation accélère moins bien** (×2,4 pour un idéal de ×3, PR) : lecture depuis
  Cloud Storage, `count()` de N, démarrage des tâches. Une partie du travail ne se
  parallélise pas (loi d'Amdahl).
- **Le plus gros cluster est aussi le moins cher par itération** : 3 × 67,5 = 202, puis
  5 × 24,8 = 124, puis 7 × 15,3 = 107 machine·secondes.
- Le PPR est un peu plus rapide que le PR avec 4 et 6 workers. Il est exécuté en second,
  sur des exécuteurs déjà « chauds ». Avec **une seule mesure par configuration**, on ne
  conclut pas sur cet écart.
- Les rangs obtenus sont **identiques sur les trois clusters** (aux derniers chiffres
  près, à cause de l'ordre des additions).

---

## 4. Plan d'exécution : un seul shuffle par itération

### Le co-partitionnement

Les DataFrame n'ont pas de `partitionBy` comme les RDD. On obtient le même effet ainsi :
```python
spark.conf.set("spark.sql.shuffle.partitions", P)   # le groupBy produit aussi P partitions
links = edges.join(out_deg, "src").repartition(P, "src").localCheckpoint()   # une seule fois
ranks = (...).repartition(P, "id").localCheckpoint()                         # même P, même hachage
```
La page k est dans la partition `hash(k) mod P` **des deux côtés** : la jointure
`links.src = ranks.id` se fait sur place. Le seul échange restant est le `groupBy` des
contributions par page de destination. Son résultat est lui aussi découpé par `hash(id)`
en P parts, donc la jointure qui calcule le nouveau `ranks` est elle aussi sans shuffle.

### Le plan d'une itération (Wikipedia, 6 workers)

```
*(6) Project [id#24, v#46, dangling#47, ((v#46 * 0.15000000000000002) + ((coalesce(nanvl(s#163, null), 0.0) + (v#46 * 5.625465300774835E-4)) * 0.85)) AS rank#186]
+- *(6) SortMergeJoin [id#24], [id#156], LeftOuter
   :- *(1) Project [id#24, v#46, dangling#47]
   :  +- *(1) Scan ExistingRDD[id#24,v#46,dangling#47,rank#112]
   +- *(5) Sort [id#156 ASC NULLS FIRST], false, 0
      +- *(5) HashAggregate(keys=[id#156], functions=[sum(c#157)], output=[id#156, s#163])
         +- Exchange hashpartitioning(id#156, 48), ENSURE_REQUIREMENTS, [plan_id=600]
            +- *(4) HashAggregate(keys=[id#156], functions=[partial_sum(c#157)], output=[id#156, sum#192])
               +- *(4) Project [dst#1 AS id#156, (rank#172 / cast(deg#10L as double)) AS c#157]
                  +- *(4) SortMergeJoin [src#0], [id#169], Inner
                     :- *(2) Filter isnotnull(dst#1)
                     :  +- *(2) Scan ExistingRDD[src#0,dst#1,deg#10L]
                     +- *(3) Project [id#169, rank#172]
                        +- *(3) Filter isnotnull(id#169)
                           +- *(3) Scan ExistingRDD[id#169,v#170,dangling#171,rank#172]
```

```
>>> Exchange dans l'itération 2 : 1
```

Le seul `Exchange` est `hashpartitioning(id, 48)` sous le `HashAggregate` des
contributions. Les deux côtés de la jointure liens/rangs (`SortMergeJoin [src], [id]`)
lisent directement les données gardées (`Scan ExistingRDD`), sans `Exchange`. On compte
1 Exchange par itération en PR et en PPR, sur 2, 4 et 6 workers.

### Avant/après (démonstrations dans `demos/`)

| Version | Shuffles par itération | Problème |
|---|---|---|
| v2 (liens non découpés à l'avance) | **3** | la table des liens et les degrés sont recalculés et redistribués à chaque itération (la « solution 1 » du cours) |
| v3 (co-partitionnée) | **1** | — |

### Couper la lignée : `localCheckpoint()`

En DataFrame, chaque nouveau `ranks` est une recette qui **contient deux fois** la recette
précédente. Le plan double à chaque itération. Sans coupure (`demos/pagerank_v1.py`), sur
un graphe de **4 pages** :

| Itération | v1 (sans coupure) | v2/v3 (`localCheckpoint`) |
|---|---|---|
| 12 | 41,6 s | ~1-2 s |
| 13 | `OutOfMemoryError` | ~1-2 s |

`ranks = new_ranks.localCheckpoint()` calcule le résultat, le garde sur les exécuteurs et
remplace le plan par une simple lecture de ces blocs. **Il conserve le partitionnement** :
dans le plan, `ranks` n'a aucun `Exchange` au-dessus de lui. L'ancien `ranks` est libéré à
chaque itération (`unpersist`) pour ne pas saturer la mémoire.

Compromis : contrairement à `checkpoint()`, `localCheckpoint()` n'écrit pas sur un stockage
fiable. Si un exécuteur meurt pendant le calcul, ses blocs sont perdus et le job échoue.
On l'accepte pour un job de quelques minutes, en échange de la vitesse.

### L'AQE casse le co-partitionnement

Avec l'optimisation adaptative (activée par défaut sur Dataproc), la même itération a
**4 Exchange** au lieu de 1 (`demos/plan_aqe.py`, plans dans `preuves/plan_aqe_*.txt`) :
1. le `localCheckpoint` fait sous AQE ne transmet plus son partitionnement, et des
   `Exchange` réapparaissent au-dessus des liens et des rangs ;
2. `AQEShuffleRead coalesced` fusionne des partitions après le shuffle. Les deux côtés n'ont
   alors plus le même découpage.

`pagerank_v3.py` désactive donc l'AQE (`spark.sql.adaptive.enabled = false`) avant de
préparer les tables. On perd ses autres optimisations (gestion du déséquilibre de
partitions, choix dynamique de jointure), et on fixe P nous-mêmes.

---

## 5. Bonus : 2008 contre 2018

Même code et même critère, sur l'instantané du 1er mars 2008 (cluster 6 workers, P = 48 ;
1 Exchange par itération, somme = 1 à chaque itération ; `preuves/sortie_full-2008.txt`).

| | 2008 | 2018 |
|---|---|---|
| Pages N | 3 676 126 | 13 685 337 |
| Liens | 50 270 571 | 163 380 007 |
| Liens sortants de l'article Nantes | 162 | 585 |
| D (part du rang dans les impasses) | 0,027 | 0,0006 |
| Temps par itération PR / PPR (6 workers) | 6,7 s / 4,3 s | 15,3 s / 11,8 s |

Les valeurs de PR ne se comparent pas directement d'une année à l'autre (N change : le rang
moyen 1/N est 3,7 fois plus grand en 2008). On compare donc les **classements**.

### Le centre de Wikipedia : même centre, autre structure

![Évolution des classements 2008 → 2018](preuves/evolution_2008_2018.png)

| # | 2008 | 2018 |
|---|---|---|
| 1 | **United States** | **United States** |
| 2 | United Kingdom | World War II |
| 3 | **2007** | United Kingdom |
| 4 | Germany | Germany |
| 5 | **2006** | The New York Times |
| 6 | England | Association football |
| 7 | Race and ethnicity in the United States Census | List of sovereign states |
| 8 | Canada | Race and ethnicity in the United States Census |
| 9 | **2005** | India |
| 10 | World War II | Canada |

(top 20 complets dans `preuves/sortie_full-2008.txt` et section 1)

- **Le centre ne change pas** : *United States* est 1ʳᵉ dans les deux cas. *United Kingdom*,
  *Germany*, *Canada* et *Race and ethnicity in the United States Census* restent dans le
  top 10.
- **En 2008, six pages d'années** (2001, 2003, 2004, 2005, 2006, 2007) sont dans le top 20.
  Elles ont disparu en 2018. Explication probable, non vérifiée ici : à l'époque, les
  éditeurs liaient systématiquement les dates (liens d'années). Cette pratique a ensuite été
  abandonnée et ces liens retirés. Le classement reflète donc aussi les **conventions
  d'écriture** de Wikipedia, pas seulement l'importance des sujets.
- *World War II* monte de la 10ᵉ à la 2ᵉ place. *The New York Times* (5ᵉ en 2018) est absent
  du top 20 de 2008, ce qui va avec l'essor des références citées dans les articles.
- D passe de 0,027 à 0,0006 : en 2008, beaucoup plus de pages n'avaient aucun lien sortant
  (ébauches).

### Le voisinage de Nantes : plus pauvre et plus bruité en 2008

**PPR 2008** : on retrouve la géographie (Loire-Atlantique, Brittany, Pays de la Loire), des
lieux nantais (*Nantes Cathedral*, *Château des ducs de Bretagne*, ici sous son vrai titre),
l'artiste nantaise *Claude Cahun*, mais aussi des pages d'années (2004 à 2007) et des pages
globales (United States, Germany, England).

**PPR/PR 2008** (même critère : PPR ≥ 1/N, PR ≥ 10/N) :

| # | Page | PPR/PR |
|---|---|---|
| 1 | Hofstra University | 335 |
| 2 | Saint-Nazaire | 325 |
| 3 | Loire-Atlantique | 274 |
| 4 | Anne of Brittany | 273 |
| 5 | Neptune (mythology) | 243 |
| 6 | Gallo language | 233 |
| 7 | 1207 | 193 |
| 8 | Edict of Nantes | 183 |
| 9 | Pays de la Loire | 176 |
| 10 | Angers | 168 |
| 11 | Service sector | 166 |
| 12 | Art film | 161 |
| 13 | Board of selectmen | 154 |
| 14 | Rennes | 154 |
| 15 | Brython | 149 |
| 16 | Saarbrücken | 136 |
| 17 | Qingdao | 136 |
| 18 | Champs-Élysées | 135 |
| 19 | La Rochelle | 133 |
| 20 | 1 E+9 m² | 131 |

- **Ce qui reste stable** : la région (Loire-Atlantique, Pays de la Loire), les villes voisines
  (Saint-Nazaire, Angers, Rennes, La Rochelle) et l'histoire bretonne (*Anne of Brittany* en
  2008, les ducs de Bretagne en 2018 ; *Edict of Nantes*).
- **Ce qui est propre à 2008** : *Saarbrücken* et *Qingdao* sont des villes jumelées avec
  Nantes, liées depuis l'article. Plusieurs pages relèvent du **bruit éditorial** : une année
  (*1207*), une page d'ordre de grandeur de surface (*1 E+9 m²*), *Service sector*,
  *Board of selectmen*, *Hofstra University* (sans lien évident avec Nantes).
- **Pourquoi** : en 2008, l'article Nantes n'avait que **162 liens**, dont une part de liens
  génériques (années, unités). Chacun de ces liens reçoit alors une grosse part du PPR. En
  2018, avec 585 liens et un graphe plus dense, le voisinage est plus **thématique** : la vie
  politique locale (*Jean-Marc Ayrault*), les infrastructures (aéroport), l'histoire du
  duché.

**Réponse à la question** : le **centre** de Wikipedia n'a pas changé (*United States*), mais
le haut du classement s'est débarrassé des pages d'années. Le **voisinage de Nantes** a
gardé son socle régional et breton, et il est devenu nettement plus riche et plus spécifique
en dix ans.

---

## Observations et limites

- **Le graphe.** 99,9 % des pages ont au moins un lien sortant (16 420 impasses
  seulement, d'où D ≈ 0,0006). En revanche, **5 380 306 pages (39 %) ne reçoivent aucun
  lien**. Le PR médian (1,35·10⁻⁸) est presque égal au minimum (0,15/N = 1,10·10⁻⁸) : la
  distribution est très inégale. Le jeu de données annonce les redirections résolues, mais
  on observe des pages qui ressemblent à des redirections (la toute première ligne du
  fichier, *AccessibleComputing → Computer accessibility*, est une redirection connue, et
  il y a les cas de la section 2). Ces pages expliqueraient l'écart entre N = 13,7 M et le
  nombre d'articles de Wikipedia anglais. C'est une **hypothèse**, que nous n'avons pas
  vérifiée systématiquement.
- **20 itérations** : après 20 itérations, l'écart à la convergence mesuré sur le petit
  graphe est de 10⁻⁸ (PR) et 10⁻⁶ (PPR). C'est négligeable devant les écarts entre pages
  voisines dans les classements.
- **Une seule mesure par configuration** : les temps n'ont pas d'intervalle de confiance.
- **L'échantillon de 10 %** (1 page source sur 10 avec tous ses liens, plus Nantes) a
  servi à valider le pipeline. Il crée beaucoup d'impasses artificielles (D ≈ 0,75), donc
  ses classements ne sont pas interprétables.

---

## Reproduire

```bash
# 1. Données -> bucket (Cloud Shell)
curl -L "https://zenodo.org/records/2539424/files/enwiki.wikilink_graph.2018-03-01.csv.gz?download=1" \
  | gcloud storage cp - gs://BUCKET/raw/enwiki-2018.csv.gz

# 2. Cluster (ici 6 workers ; 2 et 4 workers : changer --num-workers)
gcloud dataproc clusters create pr-6w --region=europe-west1 --image-version=2.2-debian12 \
  --master-machine-type=n2-standard-4 --master-boot-disk-size=80GB --master-boot-disk-type=pd-balanced \
  --num-workers=6 --worker-machine-type=n2-standard-4 --worker-boot-disk-size=80GB \
  --worker-boot-disk-type=pd-balanced --enable-component-gateway --delete-max-idle=30m

# 3. Conversion .gz -> Parquet (une seule fois)
gcloud dataproc jobs submit pyspark gs://BUCKET/code/prepare.py --cluster=pr-6w --region=europe-west1 \
  -- gs://BUCKET/raw/enwiki-2018.csv.gz gs://BUCKET/parquet/2018

# 4. PR + PPR
gcloud dataproc jobs submit pyspark gs://BUCKET/code/run_pagerank.py --cluster=pr-6w --region=europe-west1 \
  --py-files=gs://BUCKET/code/pagerank_v3.py \
  -- --edges gs://BUCKET/parquet/2018/edges --titles gs://BUCKET/parquet/2018/titles \
     --out gs://BUCKET/results/full-6w --P 48

# 5. Ne pas oublier
gcloud dataproc clusters delete pr-6w --region=europe-west1 --quiet
```

Tests locaux : `python pagerank_v3.py` (graphe du cours) et `python test_networkx_v3.py`.

---

## Références

- S. Brin, L. Page. *The Anatomy of a Large-Scale Hypertextual Web Search Engine*. 1998.
- L. Page, S. Brin, R. Motwani, T. Winograd. *The PageRank Citation Ranking: Bringing Order
  to the Web*. Stanford, 1999.
- T. H. Haveliwala. *Topic-Sensitive PageRank*. WWW 2002.
- D. F. Gleich. *PageRank Beyond the Web*. SIAM Review, 2015.
- M. Zaharia et al. *Resilient Distributed Datasets*. NSDI 2012.
- C. Consonni, D. Laniado, A. Montresor. *WikiLinkGraphs*. ICWSM 2019.
  Données : doi:10.5281/zenodo.2539424.
