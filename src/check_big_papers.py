# shows how many papers have many authors and how many links they add

import json
from pathlib import Path

RAW_DIR = Path("data/raw/2000-2025")

n_authors = []
for file in sorted(RAW_DIR.glob("page_*.json")):
    with open(file) as f:
        for w in json.load(f)["results"]:
            n_authors.append(len(w["authorships"]))

total_links = sum(n * (n - 1) // 2 for n in n_authors)
print(f"{len(n_authors)} papers, {total_links} links in total\n")

print("cutoff  papers above  share of papers  links they add  share of links")
for cutoff in [10, 20, 30, 50, 100]:
    big = [n for n in n_authors if n > cutoff]
    links = sum(n * (n - 1) // 2 for n in big)
    print(f"{cutoff:>6}  {len(big):>12}  {len(big) / len(n_authors):>15.1%}"
          f"  {links:>14}  {links / total_links:>14.1%}")

print(f"\nlargest paper has {max(n_authors)} authors")
