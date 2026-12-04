"""
run_pagerank.py — Étape 7 : le job lancé sur le cluster Dataproc.

1. lit les liens (Parquet) ;
2. PageRank -> écrit les rangs ;
3. PPR depuis Nantes -> écrit les rangs ;
4. affiche les top 20 (PR, PPR, PPR/PR) avec les titres ;
5. écrit les temps et le plan d'une itération dans metrics.json.

Usage (sur Dataproc, avec --py-files pagerank_v3.py) :
  run_pagerank.py --edges gs://.../edges_10pct --titles gs://.../titles
                  --out gs://.../results/10pct-2w --P 48
"""
import argparse
import json
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pagerank_v3 import liberer, pagerank

NANTES = 67453

parser = argparse.ArgumentParser()
parser.add_argument("--edges", required=True)
parser.add_argument("--titles", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--P", type=int, default=48)
parser.add_argument("--iters", type=int, default=20)
parser.add_argument("--seuil_ppr", type=float, default=1.0,
                    help="classement PPR/PR : on garde PPR >= seuil_ppr / N")
parser.add_argument("--seuil_pr", type=float, default=10.0,
                    help="classement PPR/PR : on garde PR >= seuil_pr / N (élimine les artefacts)")
args = parser.parse_args()

spark = (SparkSession.builder.appName(f"pagerank {args.out.rstrip('/').split('/')[-1]}")
         # pas de broadcast : les rangs de 13,7 M pages ne doivent pas être copiés partout
         .config("spark.sql.autoBroadcastJoinThreshold", -1)
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

edges = spark.read.parquet(args.edges).select("src", "dst")
metrics = {"edges": args.edges, "P": args.P,
           "executors": spark.sparkContext.getConf().get("spark.executor.instances", "?"),
           "runs": {}}

# ---------------------------------------------------------------- PR puis PPR
for nom, source in [("pr", None), ("ppr", NANTES)]:
    print(f"\n################ {nom.upper()} ################", flush=True)
    t0 = time.time()
    ranks, info = pagerank(spark, edges, P=args.P, n_iter=args.iters, source=source,
                           verbose=True, explain_iter=2)
    t = time.time()
    ranks.write.mode("overwrite").parquet(f"{args.out}/{nom}")
    info["t_ecriture_s"] = round(time.time() - t, 2)
    info["t_total_s"] = round(time.time() - t0, 2)
    metrics["runs"][nom] = info
    print(f"{nom} : préparation {info['t_preparation_s']} s | "
          f"itération moyenne {info['t_moyen_iteration_s']} s | total {info['t_total_s']} s",
          flush=True)
    liberer(spark)        # on vide la mémoire avant le calcul suivant

# ---------------------------------------------------------------- top 20
titles = spark.read.parquet(args.titles)
pr = spark.read.parquet(f"{args.out}/pr").withColumnRenamed("rank", "pr")
ppr = spark.read.parquet(f"{args.out}/ppr").withColumnRenamed("rank", "ppr")
both = pr.join(ppr, "id").join(titles, "id", "left")

print("\n===== TOP 20 PageRank =====")
both.orderBy(F.desc("pr")).select("id", "title", "pr").show(20, truncate=False)
print("===== TOP 20 PPR depuis Nantes =====")
both.orderBy(F.desc("ppr")).select("id", "title", "ppr").show(20, truncate=False)
N = metrics["runs"]["pr"]["N"]
print(f"===== TOP 20 PPR/PR (Nantes exclue, PPR >= {args.seuil_ppr:g}/N, PR >= {args.seuil_pr:g}/N) =====")
(both.where((F.col("id") != NANTES)
            & (F.col("ppr") >= args.seuil_ppr / N)
            & (F.col("pr") >= args.seuil_pr / N))
     .withColumn("ratio", F.col("ppr") / F.col("pr"))
     .orderBy(F.desc("ratio")).select("id", "title", "ppr", "pr", "ratio")
     .show(20, truncate=False))

# ---------------------------------------------------------------- métriques
texte = json.dumps(metrics, indent=2, ensure_ascii=False)
spark.createDataFrame([(texte,)], ["value"]).coalesce(1) \
     .write.mode("overwrite").text(f"{args.out}/metrics")
print("\n===== RÉSUMÉ DES TEMPS =====")
for nom, info in metrics["runs"].items():
    print(f"{nom:4s} | N = {info['N']:,} | P = {info['P']} | Exchange/itération = "
          f"{info['exchanges_par_iteration']} | préparation = {info['t_preparation_s']} s | "
          f"itération moyenne = {info['t_moyen_iteration_s']} s | total = {info['t_total_s']} s")

spark.stop()
