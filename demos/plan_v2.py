"""
plan_v2.py — Étape 6, bloc 1 : regarder le plan d'exécution d'UNE itération de la v2
et compter les shuffles (les "Exchange").
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder.master("local[2]").appName("plan-v2")
         # Sur 4 lignes, Spark enverrait les petites tables à tout le monde (broadcast)
         # et le plan ne ressemblerait pas à celui de Wikipedia : on l'interdit.
         .config("spark.sql.autoBroadcastJoinThreshold", -1)
         # L'AQE réécrit le plan pendant l'exécution : on la coupe pour lire le plan "pur".
         .config("spark.sql.adaptive.enabled", False)
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

D_FACTOR = 0.85
edges = spark.createDataFrame([(1, 2), (2, 1), (2, 3), (3, 1), (3, 4), (4, 1)], ["src", "dst"])

# --- Préparation, exactement comme dans pagerank_v2 -----------------------------
nodes = (edges.select(F.col("src").alias("id"))
         .union(edges.select(F.col("dst").alias("id"))).distinct())
N = nodes.count()
out_deg = edges.groupBy("src").agg(F.count("*").alias("deg"))
links = edges.join(out_deg, "src")                         # (src, dst, deg) — PAS mis de côté
ranks = nodes.withColumn("v", F.lit(1.0 / N)).withColumn("rank", F.col("v"))


def iteration(ranks, D):
    """Le corps de la boucle de pagerank_v2, sans le localCheckpoint final."""
    contribs = (links.join(ranks, links.src == ranks.id)
                .select(F.col("dst").alias("id"), (F.col("rank") / F.col("deg")).alias("c")))
    received = contribs.groupBy("id").agg(F.sum("c").alias("s"))
    return (ranks.select("id", "v").join(received, "id", "left").fillna(0.0, subset=["s"])
            .select("id", "v", ((1 - D_FACTOR) * F.col("v")
                                + D_FACTOR * (F.col("s") + F.col("v") * F.lit(D))).alias("rank")))


# On fait tourner l'itération 1 normalement (avec localCheckpoint, comme la v2),
# puis on regarde le plan de l'itération 2 : c'est le plan "typique" d'une itération.
ranks = iteration(ranks, 0.0).localCheckpoint()
new_ranks = iteration(ranks, 0.0)

# --- Le plan physique, et le comptage des Exchange ------------------------------
print("=" * 30, "PLAN PHYSIQUE D'UNE ITÉRATION (v2)", "=" * 30)
new_ranks.explain()

plan = new_ranks._jdf.queryExecution().executedPlan().toString()
exchanges = [l.strip() for l in plan.splitlines() if "Exchange" in l]
print(f"\n>>> Nombre de shuffles (Exchange) dans une itération : {len(exchanges)}")
for e in exchanges:
    print("    ", e[e.index("Exchange"):])

spark.stop()
