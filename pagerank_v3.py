"""
pagerank_v3.py — PageRank co-partitionné (version finale, utilisée sur le cluster).

Idée (solution 3 du cours, slide 61) :
  - les liens ne changent jamais -> on les découpe UNE fois par src, en P morceaux,
    et on les garde ;
  - les rangs sont découpés par id, avec le MÊME P et la même fonction de hachage ;
  - la partie i des liens et la partie i des rangs contiennent donc les mêmes pages :
    la jointure se fait sur place, sans shuffle ;
  - le seul shuffle restant est le groupBy des contributions par page de destination.
"""
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

D_FACTOR = 0.85


def nb_exchanges(df):
    """Compte les shuffles (Exchange) dans le plan physique d'un DataFrame."""
    plan = df._jdf.queryExecution().executedPlan().toString()
    return sum(1 for ligne in plan.splitlines() if "Exchange" in ligne)


def _rdd_gardes(spark):
    """Numéros des RDD actuellement gardés en mémoire/disque par Spark."""
    return set(spark.sparkContext._jsc.getPersistentRDDs().keys())


def liberer(spark, ids=None):
    """Libère des RDD gardés (tous si ids=None) : la mémoire des workers n'est pas infinie."""
    gardes = spark.sparkContext._jsc.getPersistentRDDs()
    for i in (list(gardes.keys()) if ids is None else ids):
        if i in gardes:
            gardes[i].unpersist(False)


def pagerank(spark, edges, P, n_iter=20, source=None, verbose=False, explain_iter=None):
    """edges : DataFrame (src, dst). P : nombre de partitions.
    source=None -> PageRank ; source=id -> PPR.
    Renvoie (ranks, info) où info contient N, les temps et le plan d'une itération."""

    # Le groupBy doit produire P partitions, comme les liens et les rangs :
    # sinon la page k ne tomberait pas dans le même morceau des deux côtés.
    spark.conf.set("spark.sql.shuffle.partitions", P)

    # L'AQE (activée par défaut sur Dataproc) fait perdre au localCheckpoint son
    # partitionnement et regroupe les partitions : elle casse le co-partitionnement.
    # Démonstration : plan_aqe.py. On la coupe pour ce job.
    spark.conf.set("spark.sql.adaptive.enabled", False)

    # ------------------------------------------------------------------ préparation
    t0 = time.time()
    out_deg = edges.groupBy("src").agg(F.count("*").alias("deg"))

    # Les liens, découpés UNE fois par src en P morceaux, et gardés.
    links = (edges.join(out_deg, "src")
             .repartition(P, "src")
             .localCheckpoint())

    # Les pages : sources + cibles, avec v et un drapeau "impasse" calculés une fois.
    nodes = (edges.select(F.col("src").alias("id"))
             .union(edges.select(F.col("dst").alias("id"))).distinct())
    N = nodes.count()
    if source is None:
        v = F.lit(1.0 / N)
    else:
        v = F.when(F.col("id") == source, 1.0).otherwise(0.0)
    avant = _rdd_gardes(spark)
    ranks = (nodes.join(out_deg.withColumnRenamed("src", "id"), "id", "left")
             .select("id",
                     v.alias("v"),
                     F.col("deg").isNull().alias("dangling"))   # pas de lien sortant
             .withColumn("rank", F.col("v"))
             .repartition(P, "id")          # même P, même hachage que les liens
             .localCheckpoint())
    ids_ranks = _rdd_gardes(spark) - avant  # les blocs de ce ranks-là
    t_prep = time.time() - t0
    if verbose:
        print(f"préparation : {t_prep:.1f} s  (N = {N:,} pages, P = {P})", flush=True)

    # ------------------------------------------------------------------ itérations
    temps = []
    plan, n_exchange = None, None
    for i in range(1, n_iter + 1):
        t = time.time()

        # D : plus besoin de jointure, on filtre le drapeau
        D = ranks.where("dangling").agg(F.sum("rank")).first()[0] or 0.0

        # jointure liens ⋈ rangs : les deux sont découpés pareil -> pas de shuffle
        contribs = (links.join(ranks.select("id", "rank"), links.src == ranks.id)
                    .select(F.col("dst").alias("id"),
                            (F.col("rank") / F.col("deg")).alias("c")))

        # LE shuffle autorisé : regrouper les contributions par page de destination
        received = contribs.groupBy("id").agg(F.sum("c").alias("s"))

        new_ranks = (ranks.select("id", "v", "dangling")
                     .join(received, "id", "left")
                     .fillna(0.0, subset=["s"])
                     .select("id", "v", "dangling",
                             ((1 - D_FACTOR) * F.col("v")
                              + D_FACTOR * (F.col("s") + F.col("v") * F.lit(D))).alias("rank")))

        if explain_iter == i:
            plan = new_ranks._jdf.queryExecution().executedPlan().toString()
            n_exchange = nb_exchanges(new_ranks)
            print(f"\n===== PLAN PHYSIQUE DE L'ITÉRATION {i} =====\n{plan}")
            print(f">>> Exchange dans l'itération {i} : {n_exchange}\n", flush=True)

        avant = _rdd_gardes(spark)
        ranks = new_ranks.localCheckpoint()     # coupe la lignée (étape 4)
        liberer(spark, ids_ranks)               # l'ancien ranks ne sert plus : on le libère
        ids_ranks = _rdd_gardes(spark) - avant
        temps.append(time.time() - t)

        if verbose:
            total = ranks.agg(F.sum("rank")).first()[0]
            print(f"itération {i:2d} | D = {D:.4f} | somme = {total:.6f} | {temps[-1]:.2f} s",
                  flush=True)

    info = {"N": N, "P": P, "n_iter": n_iter, "source": source,
            "t_preparation_s": round(t_prep, 2),
            "t_iterations_s": [round(x, 2) for x in temps],
            "t_moyen_iteration_s": round(sum(temps) / len(temps), 2),
            "exchanges_par_iteration": n_exchange, "plan_iteration": plan}
    return ranks.select("id", "rank"), info


if __name__ == "__main__":
    spark = (SparkSession.builder.master("local[2]").appName("pagerank-v3")
             .config("spark.sql.autoBroadcastJoinThreshold", -1)
             .getOrCreate())                    # AQE laissée par défaut : la fonction la coupe
    spark.sparkContext.setLogLevel("ERROR")

    edges = spark.createDataFrame([(1, 2), (2, 1), (2, 3), (3, 1), (3, 4), (4, 1)],
                                  ["src", "dst"])
    ranks, info = pagerank(spark, edges, P=4, n_iter=20, verbose=True, explain_iter=2)
    print("RDD encore gardés à la fin :", len(_rdd_gardes(spark)), "(les liens + le dernier ranks)")
    ranks.orderBy("id").show()
    spark.stop()
