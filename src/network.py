"""
src/network.py
Builds the co-authorship network for a time window. Everyone imports this, so all parts use the same network.

    from network import build_network
    G = build_network(2015, 2017)                     # main network: Swiss authors only
    G = build_network(2015, 2017, with_non_swiss=True)  # wider network, only for robustness checks

Nodes: every author with at least one paper in the window (also those with no co-authors, as isolated nodes).
Edges: two authors who wrote a paper together in the window. Weight "n_papers" = number of shared papers.
Each node has the columns of authors.csv as attributes, e.g. G.nodes[a]["gender"].
"""

from pathlib import Path

import networkx as nx
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data" / "processed"


def build_network(start_year, end_year, with_non_swiss=False):
    folder = DATA / "with_non_swiss" if with_non_swiss else DATA

    authors = pd.read_csv(folder / "authors.csv")
    authorships = pd.read_csv(folder / "authorships.csv")
    papers = pd.read_csv(folder / "papers.csv")
    edges = pd.read_csv(folder / "edges.csv")

    # authors with at least one paper in the window
    papers_in_window = papers.loc[papers["year"].between(start_year, end_year), "paper_id"]
    active = authorships.loc[authorships["paper_id"].isin(papers_in_window), "author_id"].unique()

    # edges in the window, shared papers added up per pair
    window = edges[edges["year"].between(start_year, end_year)]
    window = window.groupby(["author_1", "author_2"], as_index=False)["n_papers"].sum()

    G = nx.Graph()
    G.add_nodes_from(active)
    G.add_weighted_edges_from(window.itertuples(index=False), weight="n_papers")

    info = authors.set_index("author_id").to_dict("index")
    nx.set_node_attributes(G, {a: info[a] for a in G.nodes})
    return G


if __name__ == "__main__":
    # quick check: python src/network.py
    G = build_network(2015, 2017)
    genders = pd.Series(nx.get_node_attributes(G, "gender")).value_counts()
    print(f"2015-2017: {G.number_of_nodes()} authors, {G.number_of_edges()} edges, "
          f"{nx.number_of_isolates(G)} isolated")
    print(genders.to_string())
