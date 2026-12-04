"""
graphique_temps.py — Étape 8 : le graphique des temps pour le README.

Lit les metrics.json des trois exécutions (2, 4 et 6 workers) et produit
preuves/temps.png : temps moyen par itération + accélération comparée à l'idéal.
"""
import json
import glob

import matplotlib
matplotlib.use("Agg")                 # pas de fenêtre : on écrit juste un fichier PNG
import matplotlib.pyplot as plt

WORKERS = [2, 4, 6]
runs = {}
for w in WORKERS:
    fichier = glob.glob(f"preuves/metrics/full-{w}w/part-*.txt")[0]
    runs[w] = json.load(open(fichier))["runs"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

# --- 1) temps moyen d'une itération -----------------------------------------
for nom, style, decalage in [("pr", "o-", 8), ("ppr", "s--", -14)]:
    t = [runs[w][nom]["t_moyen_iteration_s"] for w in WORKERS]
    ax1.plot(WORKERS, t, style, label=nom.upper())
    for w, v in zip(WORKERS, t):        # PR au-dessus du point, PPR en dessous
        ax1.annotate(f"{v:.1f} s", (w, v), textcoords="offset points", xytext=(8, decalage))
ax1.set_xticks(WORKERS)
ax1.set_xlim(1.6, 6.8)
ax1.set_ylim(0, 1.2 * max(runs[2]["pr"]["t_moyen_iteration_s"], runs[2]["ppr"]["t_moyen_iteration_s"]))
ax1.set_xlabel("nombre de workers (n2-standard-4)")
ax1.set_ylabel("temps moyen d'une itération (s)")
ax1.set_title("Temps par itération (Wikipedia 2018, 20 itérations)")
ax1.grid(alpha=0.3)
ax1.legend()

# --- 2) accélération par rapport à 2 workers ---------------------------------
ax2.plot(WORKERS, [w / 2 for w in WORKERS], ":", color="gray", label="idéal (linéaire)")
for nom, cle, style in [("PR itération", ("pr", "t_moyen_iteration_s"), "o-"),
                        ("PPR itération", ("ppr", "t_moyen_iteration_s"), "s--"),
                        ("PR préparation", ("pr", "t_preparation_s"), "^-.")]:
    base = runs[2][cle[0]][cle[1]]
    ax2.plot(WORKERS, [base / runs[w][cle[0]][cle[1]] for w in WORKERS], style, label=nom)
ax2.set_xticks(WORKERS)
ax2.set_xlabel("nombre de workers")
ax2.set_ylabel("accélération (temps 2 workers / temps)")
ax2.set_title("Accélération comparée à l'idéal")
ax2.grid(alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig("preuves/temps.png", dpi=150)
print("Graphique écrit dans preuves/temps.png")

# --- le même contenu en tableau Markdown, prêt à coller dans le README -------
print("\n| Workers | PR préparation | PR itération | PPR préparation | PPR itération |")
print("|---|---|---|---|---|")
for w in WORKERS:
    p, q = runs[w]["pr"], runs[w]["ppr"]
    print(f"| {w} | {p['t_preparation_s']:.0f} s | {p['t_moyen_iteration_s']:.1f} s | "
          f"{q['t_preparation_s']:.0f} s | {q['t_moyen_iteration_s']:.1f} s |")
