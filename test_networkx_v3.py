"""
test_networkx_v3.py — Étape 6 : on refait la validation networkx avec la v3 co-partitionnée.

On compare sur un graphe aléatoire de 60 pages, AVEC des impasses (pages sans lien
sortant) pour tester le terme D, en PageRank classique ET en PPR.
"""
import random

import networkx as nx
from pyspark.sql import SparkSession

from pagerank_v3 import pagerank as _pr

def pagerank(spark, df, n_iter, source=None):
    return _pr(spark, df, P=4, n_iter=n_iter, source=source)[0]

# --- 1) Un petit graphe aléatoire, avec des impasses ------------------------
random.seed(42)
N_PAGES = 60
edges = set()
for u in range(N_PAGES):
    if u % 7 == 0:                 # 1 page sur 7 n'a AUCUN lien sortant -> impasse
        continue
    for _ in range(random.randint(1, 6)):
        edges.add((u, random.randrange(N_PAGES)))
edges = sorted(edges)
SOURCE = 1                         # notre "Nantes" pour le PPR

G = nx.DiGraph()
G.add_edges_from(edges)
impasses = [n for n in G.nodes if G.out_degree(n) == 0]
print(f"Graphe : {G.number_of_nodes()} pages, {G.number_of_edges()} liens, "
      f"{len(impasses)} impasses")

# --- 2) La référence networkx (calculée jusqu'à convergence complète) -------
ref_pr = nx.pagerank(G, alpha=0.85, tol=1e-12, max_iter=1000)
ref_ppr = nx.pagerank(G, alpha=0.85, tol=1e-12, max_iter=1000,
                      personalization={SOURCE: 1.0})

# --- 3) Notre version Spark --------------------------------------------------
spark = SparkSession.builder.master("local[2]").appName("test-networkx").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
df = spark.createDataFrame(edges, ["src", "dst"])


def ecart_max(nos_rangs, ref):
    """Plus grand écart absolu entre nos rangs et ceux de networkx."""
    nos = {r["id"]: r["rank"] for r in nos_rangs.collect()}
    assert set(nos) == set(ref), "les deux n'ont pas les mêmes pages !"
    return max(abs(nos[p] - ref[p]) for p in ref), sum(nos.values())


for nom, source, ref in [("PageRank", None, ref_pr), ("PPR", SOURCE, ref_ppr)]:
    for n_iter in (20, 100):
        ecart, somme = ecart_max(pagerank(spark, df, n_iter=n_iter, source=source), ref)
        print(f"{nom:8s} | {n_iter:3d} itérations | écart max avec networkx = {ecart:.2e}"
              f" | somme = {somme:.10f}")

spark.stop()
