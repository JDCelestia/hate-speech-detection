"""Text cleaning shared by train.py and app.py (one copy, so they never drift apart)."""
import re
import html


def clean(text: str) -> str:
    text = html.unescape(str(text)).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # links
    text = re.sub(r"@\w+", " ", text)               # @mentions (privacy)
    text = re.sub(r"\brt\b", " ", text)             # retweet marker
    text = re.sub(r"[^a-z\s]", " ", text)           # keep letters only
    return re.sub(r"\s+", " ", text).strip()
