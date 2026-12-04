"""
prepare.py — Étape 3 : conversion du graphe Wikipedia (.gz) en Parquet.

Usage : spark-submit prepare.py <chemin_du_gz> <dossier_de_sortie>
Exemple : prepare.py gs://BUCKET/raw/enwiki-2018.csv.gz gs://BUCKET/parquet/2018
"""
import sys
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

# ---------------------------------------------------------------------------
# Bloc 1 : paramètres et session Spark
# ---------------------------------------------------------------------------
RAW = sys.argv[1]          # le fichier .gz d'origine
OUT = sys.argv[2]          # dossier où écrire les fichiers Parquet
NANTES = 67453             # identifiant de l'article Nantes (donné par l'énoncé)
NB_FICHIERS = 64           # nombre de morceaux Parquet à écrire

spark = SparkSession.builder.appName("prepare-wikilinks").getOrCreate()


def chrono(etiquette, debut):
    print(f"[TEMPS] {etiquette} : {time.time() - debut:.1f} s", flush=True)


# ---------------------------------------------------------------------------
# Bloc 2 : lire le .gz (la seule lecture sur UN seul cœur) et le réécrire
#          tel quel en Parquet découpé en NB_FICHIERS morceaux
# ---------------------------------------------------------------------------
schema = StructType([
    StructField("page_id_from", IntegerType()),
    StructField("page_title_from", StringType()),
    StructField("page_id_to", IntegerType()),
    StructField("page_title_to", StringType()),
])

t = time.time()
brut = (spark.read
        .option("sep", "\t")       # séparateur = tabulation
        .option("header", True)    # 1re ligne = noms des colonnes
        .option("quote", "")       # pas de guillemets : un " dans un titre reste un "
        .schema(schema)            # schéma donné -> Spark ne relit pas le fichier pour deviner
        .csv(RAW))
print(f"Partitions à la lecture du .gz : {brut.rdd.getNumPartitions()}", flush=True)

(brut.repartition(NB_FICHIERS)
     .write.mode("overwrite").parquet(f"{OUT}/links_full"))
chrono("lecture .gz + écriture links_full", t)

# À partir d'ici on ne touche plus jamais au .gz : on relit le Parquet, en parallèle.
full = spark.read.parquet(f"{OUT}/links_full")
print(f"Partitions à la lecture du Parquet : {full.rdd.getNumPartitions()}", flush=True)

# ---------------------------------------------------------------------------
# Bloc 3 : la table des liens (src, dst), uniquement des entiers
# ---------------------------------------------------------------------------
t = time.time()
edges = (full
         .select(F.col("page_id_from").alias("src"), F.col("page_id_to").alias("dst"))
         .where(F.col("src").isNotNull() & F.col("dst").isNotNull())
         .distinct())              # un lien compté une seule fois
edges.write.mode("overwrite").parquet(f"{OUT}/edges")
chrono("écriture edges", t)

# ---------------------------------------------------------------------------
# Bloc 4 : la table des titres (id, title), une ligne par page
#          (sources ET cibles : c'est l'ensemble des N pages de l'énoncé)
# ---------------------------------------------------------------------------
t = time.time()
titles = (full.select(F.col("page_id_from").alias("id"), F.col("page_title_from").alias("title"))
          .unionByName(full.select(F.col("page_id_to").alias("id"),
                                   F.col("page_title_to").alias("title")))
          .where(F.col("id").isNotNull())
          .dropDuplicates(["id"]))
titles.write.mode("overwrite").parquet(f"{OUT}/titles")
chrono("écriture titles", t)

# ---------------------------------------------------------------------------
# Bloc 5 : l'échantillon de 10 % pour les tests
#          On garde 1 page source sur 10 AVEC tous ses liens sortants,
#          et on garde toujours Nantes (sinon le PPR n'a pas de point de départ).
# ---------------------------------------------------------------------------
t = time.time()
edges = spark.read.parquet(f"{OUT}/edges")
sample = edges.where((F.col("src") % 10 == 0) | (F.col("src") == NANTES))
sample.write.mode("overwrite").parquet(f"{OUT}/edges_10pct")
chrono("écriture edges_10pct", t)

# ---------------------------------------------------------------------------
# Bloc 6 : vérifications
# ---------------------------------------------------------------------------
titles = spark.read.parquet(f"{OUT}/titles")
sample = spark.read.parquet(f"{OUT}/edges_10pct")
print(f"Nombre de liens (edges)          : {edges.count():,}")
print(f"Nombre de pages N (titles)       : {titles.count():,}")
print(f"Nombre de liens (échantillon 10%): {sample.count():,}")
print("Article Nantes :")
titles.where(F.col("id") == NANTES).show(truncate=False)
print("Liens sortants de Nantes :", edges.where(F.col("src") == NANTES).count())

spark.stop()
