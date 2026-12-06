"""
src/03_gender.py
Adds a gender column (woman, man, unknown) to both authors.csv files.
    1. Two name dictionaries guess from the first name: gender-guesser and WGND 2.0 (WIPO).
       A label is kept only if both agree.
    2. Claude's check of every name (data/manual/llm_gender.csv) fills in unknowns and corrects
       names that depend on the full name (e.g. Andrea + Italian surname -> man).
    3. Claude's forced best guess (data/manual/llm_gender_forced.csv) fills every Swiss author
       that is still unknown, so the main analysis has no unknowns. These are marked with
       gender_forced = True, and gender_with_unknowns keeps the label from before, for the
       robustness checks.
Also writes gender_labels.csv with every source's answer, for the accuracy check in v2.
"""

import json
from pathlib import Path

import gender_guesser.detector as gender_guesser
import pandas as pd
from global_gender_predictor import GlobalGenderPredictor

RAW_DIR = Path("data/raw/2000-2025")
OUT_DIR = Path("data/processed")
LLM_FILE = Path("data/manual/llm_gender.csv")
FORCED_FILE = Path("data/manual/llm_gender_forced.csv")

MIN_PROB = 0.9  # WGND answers below this count as "no answer"


def first_name(full_name):
    # "Maria K. Müller" -> "maria", "M. Müller" -> None (only an initial)
    full_name = full_name.replace("‐", "-").replace("–", "-")  # unusual dashes -> normal "-"
    words = full_name.split()[:-1]  # leave out the last word (surname)
    for word in words:
        word = word.strip(".,")
        if len(word.replace(".", "").replace("-", "")) > 2:  # skip initials like "M", "J.-P."
            return word.lower()
    return None


def to_label(answer):
    return {"female": "woman", "male": "man"}.get(str(answer).lower())


# ---- 1. first name of every author ----

# every way each author's name was written, from all their papers
names = {}
for file in sorted(RAW_DIR.glob("page_*.json")):
    with open(file) as f:
        for w in json.load(f)["results"]:
            for a in w["authorships"]:
                if a["author"]["id"]:
                    author_id = a["author"]["id"].replace("https://openalex.org/", "")
                    names.setdefault(author_id, []).append(a["author"]["display_name"])
                    names[author_id].append(a["raw_author_name"])

authors = pd.read_csv(OUT_DIR / "with_non_swiss" / "authors.csv")  # all authors, Swiss and non-Swiss

firsts = []
for author_id, name in zip(authors["author_id"], authors["name"]):
    # try the main name first, then the other spellings, until one has a real first name
    first = None
    for candidate in [name] + names.get(author_id, []):
        if candidate:
            first = first_name(candidate)
            if first:
                break
    firsts.append(first)

labels = pd.DataFrame({"author_id": authors["author_id"], "name": authors["name"], "first_name": firsts})


# ---- 2. the two dictionaries ----

detector = gender_guesser.Detector(case_sensitive=False)
predictor = GlobalGenderPredictor()


def guesser(n):
    answer = detector.get_gender(n)
    if answer == "unknown" and "-" in n:  # "jean-pierre" -> try "jean"
        answer = detector.get_gender(n.split("-")[0])
    return to_label(answer.replace("mostly_", ""))  # "andy" (both) gives no answer


unique_names = labels["first_name"].dropna().unique()
guesser_of = {n: guesser(n) for n in unique_names}
wgnd_of = {n: to_label(predictor.predict_gender(n, threshold=MIN_PROB)) for n in unique_names}

labels["gender_guesser"] = labels["first_name"].map(guesser_of)
labels["wgnd"] = labels["first_name"].map(wgnd_of)

# both must give the same answer
labels["dictionaries"] = [
    g if pd.notna(g) and g == w else "unknown"
    for g, w in zip(labels["gender_guesser"], labels["wgnd"])
]


# ---- 3. Claude's check ----

llm = pd.read_csv(LLM_FILE).set_index("author_id")
labels["llm"] = labels["author_id"].map(llm["llm_gender"])
labels["llm_basis"] = labels["author_id"].map(llm["llm_basis"])


def final(row):
    # not in Claude's file (non-Swiss authors) or not checked -> dictionaries only
    if pd.isna(row["llm"]) or row["llm_basis"].startswith("not checked"):
        return row["dictionaries"]
    # Claude used the full name, or the dictionaries had no answer -> Claude's label
    if row["llm_basis"] == "full name" or row["dictionaries"] == "unknown":
        return row["llm"]
    # Claude was unsure but both dictionaries agree -> keep the dictionaries' answer
    if row["llm"] == "unknown":
        return row["dictionaries"]
    # both have an answer: keep it if they agree, otherwise unknown
    return row["dictionaries"] if row["llm"] == row["dictionaries"] else "unknown"


labels["gender_with_unknowns"] = labels.apply(final, axis=1)


# ---- 4. Claude's forced guess for everyone still unknown ----

if FORCED_FILE.exists():
    forced = pd.read_csv(FORCED_FILE).drop_duplicates("author_id").set_index("author_id")
    bad = forced[~forced["forced_gender"].isin(["woman", "man"])]
    if len(bad):
        raise ValueError(f"{len(bad)} rows in {FORCED_FILE} are not 'woman' or 'man':\n{bad.head()}")
    labels["forced"] = labels["author_id"].map(forced["forced_gender"])
    labels["forced_confidence"] = labels["author_id"].map(forced["confidence"])
else:
    print(f"{FORCED_FILE} not found: unknowns stay unknown\n")
    labels["forced"] = None
    labels["forced_confidence"] = None

still_unknown = labels["gender_with_unknowns"] == "unknown"
labels["gender_forced"] = still_unknown & labels["forced"].notna()
labels["gender"] = labels["gender_with_unknowns"].where(~labels["gender_forced"], labels["forced"])
labels.to_csv(OUT_DIR / "gender_labels.csv", index=False)


# ---- 5. write gender into both authors.csv files, right after name ----

columns = ["gender", "gender_with_unknowns", "gender_forced", "forced_confidence"]
info = labels.set_index("author_id")[columns]
for folder in [OUT_DIR, OUT_DIR / "with_non_swiss"]:
    df = pd.read_csv(folder / "authors.csv").drop(columns=columns, errors="ignore")
    df.insert(2, "gender", df["author_id"].map(info["gender"]))
    for col in columns[1:]:  # extra columns go at the end, so other scripts are not affected
        df[col] = df["author_id"].map(info[col])
    df.to_csv(folder / "authors.csv", index=False)


# ---- summary (Swiss authors) ----

swiss = labels[labels["author_id"].isin(pd.read_csv(OUT_DIR / "authors.csv")["author_id"])]
print(f"Swiss authors: {len(swiss)}\n")
print("dictionaries only:")
print(swiss["dictionaries"].value_counts(normalize=True).round(3).to_string(), "\n")
print("with Claude's check, before forced guesses:")
print(swiss["gender_with_unknowns"].value_counts().to_string(), "\n")
print("final (with forced guesses):")
print(swiss["gender"].value_counts().to_string())
print(swiss["gender"].value_counts(normalize=True).round(3).to_string())
print(f"\nforced guesses: {swiss['gender_forced'].sum()} "
      f"({swiss['gender_forced'].mean():.1%} of Swiss authors)")
print(swiss.loc[swiss["gender_forced"], "forced_confidence"].value_counts().to_string())