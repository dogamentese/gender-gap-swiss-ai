"""
src/02_clean.py
Turns the raw OpenAlex pages into papers.csv, authorships.csv, authors.csv and edges.csv in data/processed/.
"""

import json
from itertools import combinations
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/2000-2025")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_AUTHORS = 30  # removing papers that has more than MAX_AUTHORS number of authors to not to clog up the network

# OpenAlex "authors" that are not people (found by checking authors.csv by hand)
NOT_PEOPLE = [
    "A5051351817",  # Jsps Fellow
    "A5093456018",  # Engineering Proceedings Editorial Office
    "A5098536775",  # several names merged into one
    "A5164272750",  # CENTAL, UCLouvain, Belgium
]


def short(openalex_id):
    # "https://openalex.org/A123" -> "A123"
    return openalex_id.replace("https://openalex.org/", "") if openalex_id else None


works = []
for file in sorted(RAW_DIR.glob("page_*.json")):
    with open(file) as f:
        works += json.load(f)["results"]


paper_rows = []
authorship_rows = []
for w in works:
    paper_id = short(w["id"])
    paper_rows.append({
        "paper_id": paper_id,
        "doi": w["doi"],
        "year": w["publication_year"],
        "title": w["title"],
        "topic": w["primary_topic"]["display_name"] if w["primary_topic"] else None,
        "n_authors_raw": len(w["authorships"]),
    })
    for a in w["authorships"]:
        institutions = a["institutions"]
        swiss_institutions = [i["display_name"] for i in institutions if i["country_code"] == "CH"]
        authorship_rows.append({
            "paper_id": paper_id,
            "author_id": short(a["author"]["id"]),
            "name": a["author"]["display_name"],
            "position": a["author_position"],
            "year": w["publication_year"],
            "swiss_here": len(swiss_institutions) > 0,
            "institution": institutions[0]["display_name"] if institutions else None,
            "swiss_institution": swiss_institutions[0] if swiss_institutions else None,
        })

papers = pd.DataFrame(paper_rows)
authorships = pd.DataFrame(authorship_rows)
log = [("downloaded", len(papers))]

# drop duplicate papers (same id, or same DOI when there is one)
papers = papers.drop_duplicates("paper_id")
papers = papers[papers["doi"].isna() | ~papers["doi"].duplicated()]
log.append(("after removing duplicates", len(papers)))


if MAX_AUTHORS:
    papers = papers[papers["n_authors_raw"] <= MAX_AUTHORS]
    log.append((f"after removing papers with >{MAX_AUTHORS} authors", len(papers)))

# drop authors with no openalex id
authorships = authorships[authorships["paper_id"].isin(papers["paper_id"])]
n_before = len(authorships)
authorships = authorships.dropna(subset=["author_id"])
authorships = authorships.drop_duplicates(["paper_id", "author_id"])
authorships = authorships[~authorships["author_id"].isin(NOT_PEOPLE)]
log.append(("authorships removed (no author id, listed twice, or not a person)", n_before - len(authorships)))


authors = authorships.groupby("author_id").agg(
    name=("name", lambda x: x.mode()[0]),
    n_papers=("paper_id", "nunique"),
    first_year=("year", "min"),
    last_year=("year", "max"),
    institution=("institution", lambda x: x.mode()[0] if x.notna().any() else None),
    is_swiss=("swiss_here", "any"),
).reset_index()

# Swiss authors get their most common Swiss institution instead
# (e.g. PhD in the US, then a few papers at UZH -> UZH, not the US university)
swiss_institution = (
    authorships.dropna(subset=["swiss_institution"])
    .groupby("author_id")["swiss_institution"]
    .agg(lambda x: x.mode()[0])
)
authors["institution"] = authors["author_id"].map(swiss_institution).fillna(authors["institution"])

log.append(("authors", len(authors)))
log.append(("Swiss authors", authors["is_swiss"].sum()))

authorships = authorships.merge(authors[["author_id", "is_swiss"]], on="author_id")

papers = papers.merge(
    authorships.groupby("paper_id").size().rename("n_authors").reset_index(),
    on="paper_id",
)

# edges = every pair of authors on the same paper, counted per year
edge_rows = []
for (paper_id, year), group in authorships.groupby(["paper_id", "year"]):
    for a1, a2 in combinations(sorted(group["author_id"]), 2):
        edge_rows.append((a1, a2, year))

edges = (
    pd.DataFrame(edge_rows, columns=["author_1", "author_2", "year"])
    .groupby(["author_1", "author_2", "year"]).size()
    .rename("n_papers").reset_index()
)
log.append(("edges (author pair per year)", len(edges)))

# Swiss-only versions: keep Swiss authors, and edges where both authors are Swiss
# our definition of Swiss = Swiss affiliation on at least one paper (so someone who spent one year at ETH and then moved abroad counts as Swiss for all their papers)
swiss = set(authors.loc[authors["is_swiss"], "author_id"])
authors_ch = authors[authors["author_id"].isin(swiss)]
authorships_ch = authorships[authorships["author_id"].isin(swiss)]
edges_ch = edges[edges["author_1"].isin(swiss) & edges["author_2"].isin(swiss)]
log.append(("Swiss-only edges", len(edges_ch)))


def save(folder, authors, authorships, edges):
    folder.mkdir(parents=True, exist_ok=True)
    papers[["paper_id", "year", "title", "n_authors", "topic"]].to_csv(folder / "papers.csv", index=False)
    authorships[["paper_id", "author_id", "position", "is_swiss"]].to_csv(folder / "authorships.csv", index=False)
    authors.to_csv(folder / "authors.csv", index=False)
    edges.to_csv(folder / "edges.csv", index=False)


# main files: Swiss authors only
save(OUT_DIR, authors_ch, authorships_ch, edges_ch)
# wider network with non-Swiss co-authors, only for robustness checks
save(OUT_DIR / "with_non_swiss", authors, authorships, edges)

log = pd.DataFrame(log, columns=["step", "count"])
log.to_csv(OUT_DIR / "cleaning_log.csv", index=False)
print(log.to_string(index=False))