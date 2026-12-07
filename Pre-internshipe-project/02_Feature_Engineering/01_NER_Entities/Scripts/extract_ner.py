import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import spacy
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent
CFG = json.loads((BASE_DIR / "../Metadata/config.json").read_text(encoding="utf-8"))

def dedupe(items):
    return list(dict.fromkeys(items))

def main():
    input_csv = (BASE_DIR / CFG["input_csv"]).resolve()
    output_csv = (BASE_DIR / CFG["output_csv"]).resolve()
    summary_json = (BASE_DIR / CFG["summary_json"]).resolve()
    df = pd.read_csv(input_csv, dtype=str).fillna("")
    nlp = spacy.load(CFG["spacy_model"], disable=["tagger", "parser", "attribute_ruler", "lemmatizer"])
    texts = [f"{t}. {s}" for t, s in zip(df["title"], df["summary"])]
    orgs_col, persons_col, gpes_col, all_col = [], [], [], []
    for doc in tqdm(nlp.pipe(texts, batch_size=int(CFG["batch_size"])), total=len(texts), desc="NER"):
        orgs, persons, gpes, all_ents = [], [], [], []
        for ent in doc.ents:
            txt = " ".join(ent.text.split()).strip()
            if len(txt) < 2:
                continue
            if ent.label_ == "ORG":
                orgs.append(txt)
            elif ent.label_ == "PERSON":
                persons.append(txt)
            elif ent.label_ == "GPE":
                gpes.append(txt)
            all_ents.append(f"{ent.label_}:{txt}")
        orgs_col.append("; ".join(dedupe(orgs)))
        persons_col.append("; ".join(dedupe(persons)))
        gpes_col.append("; ".join(dedupe(gpes)))
        all_col.append("; ".join(dedupe(all_ents)))
    df["entities_org"] = orgs_col
    df["entities_person"] = persons_col
    df["entities_gpe"] = gpes_col
    df["all_entities"] = all_col
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8")
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": f"spacy:{CFG['spacy_model']}",
        "total_articles": int(len(df)),
        "articles_with_any_entity": int((df["all_entities"] != "").sum()),
        "articles_with_org": int((df["entities_org"] != "").sum()),
        "articles_with_person": int((df["entities_person"] != "").sum()),
        "articles_with_gpe": int((df["entities_gpe"] != "").sum()),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("NER saved:", len(df))

if __name__ == "__main__":
    main()
