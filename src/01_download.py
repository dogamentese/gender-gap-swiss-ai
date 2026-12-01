"""
Downloads paper records (metadata only, no PDFs) from OpenAlex for
AI papers with at least one Swiss author, and saves every page as raw JSON.

Usage:
    export OPENALEX_KEY=your_key_here
    python src/A_01_download.py --years 2015-2025     

Output:
    data/raw/<years>/page_001.json, page_002.json, ...
    data/raw/<years>/download_info.json  (date, query, counts)
"""

import json
import os
import time
from datetime import date
from pathlib import Path

import requests

YEARS = "2000-2025"  # change to "2015-2025" for the full data

out_dir = Path("data/raw") / YEARS
out_dir.mkdir(parents=True, exist_ok=True)

params = {
    "filter": f"authorships.institutions.country_code:CH,"
              f"primary_topic.subfield.id:1702,"
              f"publication_year:{YEARS}",
    "select": "id,doi,title,publication_year,authorships,primary_topic",
    "per_page": 100,
    "cursor": "*",
    "api_key": os.environ["OPENALEX_KEY"],
}

page = 1
n_papers = 0

while params["cursor"]:
    data = requests.get("https://api.openalex.org/works", params=params).json()

    with open(out_dir / f"page_{page:03d}.json", "w") as f:
        json.dump(data, f)

    n_papers += len(data["results"])
    print(f"page {page}: {n_papers} papers so far")

    params["cursor"] = data["meta"]["next_cursor"]
    page += 1
    time.sleep(0.2)

print(f"Done. Saved {n_papers}, OpenAlex count {data['meta']['count']}")

with open(out_dir / "download_date.txt", "w") as f:
    f.write(str(date.today()))