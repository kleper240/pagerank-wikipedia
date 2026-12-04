"""
graphique_2008.py — Bonus : comment les top 20 ont changé entre 2008 et 2018.

Lit les top 20 (PR et PPR) dans les sorties des deux exécutions
(preuves/sortie_full-2008.txt et preuves/sortie_full-6w.txt) et dessine,
pour chaque classement, un « graphique de pente » : rang en 2008 à gauche,
rang en 2018 à droite, une ligne par page présente dans les deux top 20.
Écrit preuves/evolution_2008_2018.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FICHIERS = {"2008": "preuves/sortie_full-2008.txt", "2018": "preuves/sortie_full-6w.txt"}


def lire_top20(fichier, titre_section):
    """Renvoie la liste ordonnée des titres du tableau qui suit `titre_section`."""
    titres, dedans = [], False
    for ligne in open(fichier, encoding="utf-8"):
        if titre_section in ligne:
            dedans = True
            continue
        if dedans:
            if ligne.startswith("====="):
                break
            if ligne.startswith("|") and not ligne.startswith("|id"):
                titres.append(ligne.split("|")[2].strip())
    return titres[:20]


def pente(ax, avant, apres, titre):
    communs = set(avant) & set(apres)
    for i, t in enumerate(avant):            # colonne 2008
        couleur = "black" if t in communs else "gray"
        ax.text(-0.05, i, f"{i + 1}. {t}", ha="right", va="center", fontsize=8, color=couleur)
    for j, t in enumerate(apres):            # colonne 2018
        couleur = "black" if t in communs else "gray"
        ax.text(1.05, j, f"{j + 1}. {t}", ha="left", va="center", fontsize=8, color=couleur)
    for t in communs:                        # une ligne par page présente les deux années
        i, j = avant.index(t), apres.index(t)
        ax.plot([0, 1], [i, j], "o-", color="tab:blue" if j <= i else "tab:orange",
                linewidth=1.5, markersize=4)
    ax.set_xlim(-1.6, 2.6)
    ax.set_ylim(len(avant) - 0.5, -1.5)
    ax.text(0, -1.2, "2008", ha="center", fontsize=11, weight="bold")
    ax.text(1, -1.2, "2018", ha="center", fontsize=11, weight="bold")
    ax.set_title(f"{titre}\n({len(communs)} pages sur {len(avant)} présentes les deux années)", fontsize=11)
    ax.axis("off")


pr = {a: lire_top20(f, "TOP 20 PageRank") for a, f in FICHIERS.items()}
ppr = {a: [t for t in lire_top20(f, "TOP 20 PPR depuis Nantes") if t != "Nantes"]
       for a, f in FICHIERS.items()}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7.5))
pente(ax1, pr["2008"], pr["2018"], "Top 20 PageRank")
pente(ax2, ppr["2008"], ppr["2018"], "Top PPR depuis Nantes (Nantes exclue)")
fig.text(0.5, 0.02, "bleu : monte ou reste au même rang   orange : descend   "
         "gris : absent du top de l'autre année", ha="center", fontsize=9)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig("preuves/evolution_2008_2018.png", dpi=150)
print("Graphique écrit dans preuves/evolution_2008_2018.png")
for nom, d in [("PR", pr), ("PPR", ppr)]:
    print(f"{nom} : entrées en 2018 :", [t for t in d["2018"] if t not in d["2008"]])
    print(f"{nom} : sorties depuis 2008 :", [t for t in d["2008"] if t not in d["2018"]])
