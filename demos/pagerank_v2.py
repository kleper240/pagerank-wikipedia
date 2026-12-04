"""
pagerank_v2.py — Étape 4, bloc 2 : PageRank avec la lignée coupée (localCheckpoint).

Version "naïve" : correcte, mais sans optimisation du partitionnement
(ça viendra à l'étape 6). On la teste sur le graphe à 4 pages du cours.
"""
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

D_FACTOR = 0.85   # d : probabilité de suivre un lien


def pagerank(spark, edges, n_iter=20, source=None, verbose=False):
    """edges : DataFrame (src, dst).  source=None -> PageRank ; source=id -> PPR."""

    # 1) Les N pages = toutes les sources ET toutes les cibles
    nodes = (edges.select(F.col("src").alias("id"))
             .union(edges.select(F.col("dst").alias("id")))
             .distinct())
    N = nodes.count()

    # 2) Le degré sortant de chaque page, collé à chaque lien : (src, dst, deg)
    out_deg = edges.groupBy("src").agg(F.count("*").alias("deg"))
    links = edges.join(out_deg, "src")

    # 3) Le vecteur de téléportation v, stocké comme une colonne
    if source is None:
        v = F.lit(1.0 / N)                                        # PageRank : 1/N partout
    else:
        v = F.when(F.col("id") == source, 1.0).otherwise(0.0)    # PPR : 1 sur la source
    ranks = nodes.withColumn("v", v).withColumn("rank", F.col("v"))   # on part de r = v

    for i in range(1, n_iter + 1):
        t = time.time()
        # 4) D = somme des rangs des pages SANS lien sortant (les impasses)
        D = (ranks.join(out_deg, ranks.id == out_deg.src, "left_anti")
                  .agg(F.sum("rank")).first()[0]) or 0.0

        # 5) Chaque page envoie rank/deg à chacune de ses cibles  (le "map")
        contribs = (links.join(ranks, links.src == ranks.id)
                         .select(F.col("dst").alias("id"),
                                 (F.col("rank") / F.col("deg")).alias("c")))

        # 6) Chaque page additionne ce qu'elle reçoit  (le "shuffle" + "reduce")
        received = contribs.groupBy("id").agg(F.sum("c").alias("s"))

        # 7) La formule de l'énoncé : r = (1-d)·v + d·(s + v·D)
        ranks = (ranks.select("id", "v")
                 .join(received, "id", "left")
                 .fillna(0.0, subset=["s"])            # une page qui ne reçoit rien : s = 0
                 .select("id", "v",
                         ((1 - D_FACTOR) * F.col("v")
                          + D_FACTOR * (F.col("s") + F.col("v") * F.lit(D))).alias("rank"))
                 .localCheckpoint())   # <-- NOUVEAU : on calcule ranks maintenant et on oublie son historique

        if verbose:
            total = ranks.agg(F.sum("rank")).first()[0]
            print(f"itération {i:2d} | D = {D:.4f} | somme des rangs = {total:.6f}"
                  f" | {time.time() - t:6.2f} s", flush=True)

    return ranks.select("id", "rank")


if __name__ == "__main__":
    spark = SparkSession.builder.master("local[2]").appName("pagerank-v2").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    # Le graphe du cours (slides 45-49) : 1->2, 2->1, 2->3, 3->1, 3->4, 4->1
    edges = spark.createDataFrame([(1, 2), (2, 1), (2, 3), (3, 1), (3, 4), (4, 1)],
                                  ["src", "dst"])

    print("=== 1 itération (à comparer avec le calcul à la main) ===")
    pagerank(spark, edges, n_iter=1).orderBy("id").show()

    print("=== 20 itérations ===")
    pagerank(spark, edges, n_iter=20, verbose=True).orderBy("id").show()

    spark.stop()
