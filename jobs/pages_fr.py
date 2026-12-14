"""crunch - 4 jobs sur les pages vues de Wikipedia FR (API RDD).

Usage :
  spark-submit --master spark://spark-master:7077 /work/jobs/pages_fr.py 20261101
"""
import sys
from operator import add

from pyspark import SparkConf, SparkContext

PROJETS = {"fr", "fr.m"}


def parser(ligne):
    """Retourne [(page, vues)] si la ligne est gardée, sinon []."""
    champs = ligne.split(" ")
    if len(champs) != 4:
        return []
    projet, page, vues, _ = champs
    if projet not in PROJETS or page == "-" or ":" in page:
        return []
    try:
        return [(page, int(vues))]
    except ValueError:
        return []


def nb_mots(page):
    return len([m for m in page.split("_") if m])


def main():
    if len(sys.argv) != 2:
        sys.exit("usage : pages_fr.py AAAAMMJJ")
    jour = sys.argv[1]
    chemin = f"/work/data/pageviews/{jour}/pageviews-{jour}-*.gz"

    sc = SparkContext(conf=SparkConf()
                      .setAppName(f"crunch-pages_fr-{jour}")
                      .setMaster("spark://spark-master:7077"))
    sc.setLogLevel("WARN")

    # (page, vues) agrégées sur desktop + mobile + 24 heures
    vues_par_page = (
        sc.textFile(chemin)
        .flatMap(parser)
        .reduceByKey(add)
        .cache()
    )

    # Q1 : pages distinctes
    q1 = vues_par_page.count()

    # Q2 : vues totales
    q2 = vues_par_page.values().sum()

    # Q3 : top 10 des articles
    q3 = vues_par_page.takeOrdered(10, key=lambda kv: (-kv[1], kv[0]))

    # Q4 : vues totales par nombre de mots du titre
    q4 = (
        vues_par_page.map(lambda kv: (nb_mots(kv[0]), kv[1]))
        .reduceByKey(add)
        .sortByKey()
        .collect()
    )

    sys.stdout.reconfigure(encoding="utf-8")

    def n(x):
        return f"{x:,}".replace(",", " ")

    print("=" * 60)
    print(f"Wikipedia FR (fr + fr.m) - jour {jour}")
    print("=" * 60)
    print(f"Q1 - pages distinctes : {n(q1)}")
    print(f"Q2 - vues totales     : {n(q2)}")
    print("Q3 - top 10 des articles :")
    for rang, (page, vues) in enumerate(q3, 1):
        print(f"  {rang:>2}. {page:<50} {n(vues):>12}")
    print("Q4 - vues par nombre de mots du titre :")
    for mots, vues in q4:
        print(f"  {mots:>3} mot(s) : {n(vues):>15}")
    print("=" * 60)

    sc.stop()


if __name__ == "__main__":
    main()
