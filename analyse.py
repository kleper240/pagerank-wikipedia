"""
analyse.py — Étape 8 : analyse des résultats (PR, PPR depuis Nantes, PPR/PR).

Lit les rangs calculés sur le cluster à 6 workers, les liens et les titres,
puis répond à trois questions :
  A. le graphe : combien de pages sources / cibles / impasses ? des titres en double ?
  B. PageRank contre « nombre de liens reçus » : est-ce la même chose ?
  C. le classement PPR/PR : quel seuil choisir pour qu'il ait un sens ?
Les tableaux sont écrits en CSV dans --out (petits fichiers, faciles à télécharger).
"""
import argparse

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

NANTES = 67453

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="dossier Parquet (edges, titles)")
parser.add_argument("--results", required=True, help="dossier des résultats (pr, ppr)")
parser.add_argument("--out", required=True, help="dossier où écrire les CSV")
args = parser.parse_args()

spark = SparkSession.builder.appName("analyse-pagerank").getOrCreate()
spark.sparkContext.setLogLevel("WARN")


def sauver(df, nom):
    """Écrit un petit tableau en un seul CSV, et l'affiche."""
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{args.out}/{nom}")
    df.show(25, truncate=False)


edges = spark.read.parquet(f"{args.data}/edges")
titles = spark.read.parquet(f"{args.data}/titles")
pr = spark.read.parquet(f"{args.results}/pr").withColumnRenamed("rank", "pr")
ppr = spark.read.parquet(f"{args.results}/ppr").withColumnRenamed("rank", "ppr")

# ======================================================================== A. le graphe
print("\n================ A. LE GRAPHE ================")
deg_out = edges.groupBy("src").agg(F.count("*").alias("deg_out")).withColumnRenamed("src", "id")
deg_in = edges.groupBy("dst").agg(F.count("*").alias("deg_in")).withColumnRenamed("dst", "id")
pages = (titles.join(deg_out, "id", "left").join(deg_in, "id", "left")
         .fillna(0, subset=["deg_out", "deg_in"])
         .join(pr, "id").join(ppr, "id")).cache()

N = pages.count()
stats = pages.agg(
    F.count("*").alias("N"),
    F.sum((F.col("deg_out") > 0).cast("int")).alias("pages_sources"),
    F.sum((F.col("deg_out") == 0).cast("int")).alias("impasses_deg_out_0"),
    F.sum((F.col("deg_in") == 0).cast("int")).alias("jamais_citees_deg_in_0"),
    F.sum(((F.col("deg_out") == 0) & (F.col("deg_in") == 1)).cast("int")).alias("impasses_citees_1_fois"),
    F.min("pr").alias("pr_min"), F.max("pr").alias("pr_max"),
    F.expr("percentile_approx(pr, 0.5)").alias("pr_median"))
sauver(stats, "A_stats_graphe")

print("Titres portés par plusieurs identifiants (doublons) :")
doublons = (titles.groupBy("title").agg(F.count("*").alias("nb_ids"),
                                        F.collect_list("id").alias("ids"))
            .where("nb_ids > 1"))
print("  nombre de titres en double :", doublons.count())
sauver(doublons.orderBy(F.desc("nb_ids")).limit(20)
       .withColumn("ids", F.concat_ws(" ", "ids")), "A_titres_doublons")

print("Quelques pages du top PPR/PR, vues de près :")
sauver(pages.where(F.col("title").isin("Château des Ducs de Bretagne", "Ile de Nantes",
                                       "Île de Nantes", "Brittany (region)", "Passage Pommeraye"))
       .select("id", "title", "deg_out", "deg_in", "pr", "ppr").orderBy("title"),
       "A_pages_suspectes")

# ======================================================================== B. PR vs degré entrant
print("\n================ B. PAGERANK CONTRE LIENS REÇUS ================")
top_pr = pages.orderBy(F.desc("pr")).limit(20).select("id", "title", "pr", "deg_in", "deg_out")
sauver(top_pr, "B_top20_pr")
top_in = pages.orderBy(F.desc("deg_in")).limit(20).select("id", "title", "deg_in", "pr")
sauver(top_in, "B_top20_liens_recus")

# ======================================================================== C. PPR et PPR/PR
print("\n================ C. PPR ET PPR/PR ================")
sauver(pages.orderBy(F.desc("ppr")).limit(20).select("id", "title", "ppr", "pr"), "C_top20_ppr")

ratio = (pages.where(F.col("id") != NANTES)              # Nantes elle-même : trivialement en tête
         .withColumn("ratio", F.col("ppr") / F.col("pr")))

# Seuils sur le PR exprimés en multiples de la moyenne 1/N
for k in [0, 1, 10, 100]:
    seuil = k / N
    garde = ratio.where(F.col("pr") >= seuil)
    print(f"\n--- seuil PR >= {k}/N = {seuil:.2e} : {garde.count():,} pages candidates ---")
    sauver(garde.orderBy(F.desc("ratio")).limit(20)
           .select("id", "title", "ratio", "ppr", "pr", "deg_in"),
           f"C_top20_ratio_seuil_{k}N")

spark.stop()
