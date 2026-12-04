"""
plan_aqe.py — Étape 6, bloc 3 : l'AQE casse-t-elle notre unique shuffle ?

Avec l'AQE, le plan affiché AVANT l'exécution n'est qu'un brouillon
("isFinalPlan=false") : Spark le réécrit pendant le calcul. Il faut donc
EXÉCUTER l'itération, puis regarder le plan FINAL.
"""
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

AQE = sys.argv[1] == "on"
P = 8
D_FACTOR = 0.85

spark = (SparkSession.builder.master("local[2]").appName(f"aqe-{sys.argv[1]}")
         .config("spark.sql.autoBroadcastJoinThreshold", -1)
         .config("spark.sql.adaptive.enabled", AQE)
         .config("spark.sql.shuffle.partitions", P)
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# un graphe en anneau de 1000 pages, pour avoir un peu de données
edges = spark.createDataFrame([(i, (i + 1) % 1000) for i in range(1000)]
                              + [(i, (i * 7) % 1000) for i in range(1000)], ["src", "dst"])

# préparation identique à pagerank_v3
out_deg = edges.groupBy("src").agg(F.count("*").alias("deg"))
links = edges.join(out_deg, "src").repartition(P, "src").localCheckpoint()
ranks = (edges.select(F.col("src").alias("id")).distinct()
         .withColumn("v", F.lit(1 / 1000)).withColumn("dangling", F.lit(False))
         .withColumn("rank", F.col("v")).repartition(P, "id").localCheckpoint())

# une itération, identique à pagerank_v3
contribs = (links.join(ranks.select("id", "rank"), links.src == ranks.id)
            .select(F.col("dst").alias("id"), (F.col("rank") / F.col("deg")).alias("c")))
received = contribs.groupBy("id").agg(F.sum("c").alias("s"))
new_ranks = (ranks.select("id", "v", "dangling").join(received, "id", "left")
             .fillna(0.0, subset=["s"])
             .select("id", "v", "dangling",
                     ((1 - D_FACTOR) * F.col("v") + D_FACTOR * F.col("s")).alias("rank")))

new_ranks.collect()            # on EXÉCUTE l'itération (l'AQE réécrit le plan pendant ce temps)

print(f"\n=========== AQE {'ACTIVÉE' if AQE else 'DÉSACTIVÉE'} ===========")
new_ranks.explain()            # après exécution : le plan FINAL (isFinalPlan=true avec l'AQE)

plan = new_ranks._jdf.queryExecution().executedPlan().toString()
plan = plan.split("== Initial Plan ==")[0]     # avec l'AQE : on ne compte que le plan FINAL
lignes = [l.strip() for l in plan.splitlines()]
exchanges = [l for l in lignes if "Exchange " in l and "ReusedExchange" not in l]
print(f">>> Exchange dans le plan final : {len(exchanges)}")
for l in lignes:
    if "AQEShuffleRead" in l or "BroadcastHashJoin" in l:
        print("    l'AQE a modifié :", l[l.index("+-") + 3 if "+-" in l else 0:])

spark.stop()
