"""Export the logistic regression model to docs/model.json for the GitHub Pages demo.

The web page (docs/index.html) re-implements the same cleaning + TF-IDF + logistic
regression in JavaScript, so the model runs entirely in the visitor's browser.
Run after train.py:   python3 export_web.py
"""
import json
from pathlib import Path

import joblib

BASE = Path(__file__).resolve().parent


def main():
    bundle = joblib.load(BASE / "models" / "logreg.joblib")
    vec, lr = bundle["vectorizer"], bundle["model"]
    assert vec.ngram_range == (1, 2) and vec.sublinear_tf and vec.norm == "l2" \
        and vec.smooth_idf and vec.use_idf and vec.stop_words is None, "vectorizer settings changed"

    terms = {}
    for term, idx in vec.vocabulary_.items():
        terms[term] = [round(float(vec.idf_[idx]), 6)] + \
                      [round(float(c), 6) for c in lr.coef_[:, idx]]
    data = {
        "classes": [str(c) for c in lr.classes_],
        "intercept": [round(float(b), 6) for b in lr.intercept_],
        "terms": terms,
    }
    out = BASE / "docs" / "model.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB, {len(terms):,} terms)")


if __name__ == "__main__":
    main()
