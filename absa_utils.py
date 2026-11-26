"""Shared helpers for the ABSA project: preprocessing, keyword baseline, LLM extraction, evaluation."""
import re
from typing import Literal

import numpy as np
import ollama
import pandas as pd
from pydantic import BaseModel, ValidationError
from sklearn.metrics import precision_recall_fscore_support

ASPECTS = ["scenario", "acteurs", "realisation", "musique", "image", "duree"]
SENTIMENTS = ["positive", "negative", "neutral"]
COLS = ["review_id", "aspect", "sentiment"]
MODEL_NAME = "llama3.1:8b"

# ------------------------------------------------------------------ preprocessing
_URL = re.compile(r"https?://\S+|www\.\S+")
_TAG = re.compile(r"<[^>]+>")
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]+")
_REPEAT = re.compile(r"([!?.*_-])\1{3,}")


def clean_text(text):
    """Remove URLs, HTML tags and emojis, normalize apostrophes, repeated punctuation and spaces."""
    text = _URL.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = _EMOJI.sub(" ", text)
    text = text.replace("\u2019", "'")
    text = _REPEAT.sub(r"\1\1\1", text)
    return " ".join(text.split())


def normalize(text):
    """Lowercase text for matching quotes against reviews."""
    return " ".join(str(text).lower().replace("\u2019", "'").split())


# ------------------------------------------------------------------ keyword baseline
ASPECT_KEYWORDS = {
    "scenario": ["scénario", "scenario", "histoire", "intrigue", "dénouement", "récit",
                 "rebondissement", "dialogue", "suspense", "idée"],
    "acteurs": ["acteur", "actrice", "casting", "jeux?\\b", "interprét", "comédien",
                "performance", "prestation", "personnage", "rôle"],
    "realisation": ["réalis", "mise en scène", "cinéaste", "caméra", "rythme", "plans?\\b", "montage"],
    "musique": ["musique", "bande-son", "bande son", "bande sonore", "bande originale",
                "chanson", "mélodie", "compositeur", "playlist"],
    "image": ["images?\\b", "photograph", "décor", "effets spéciaux", "fx\\b", "animation",
              "esthétique", "visuel", "couleur", "3d\\b", "cadrage", "lumière"],
    "duree": ["interminabl", "durée", "longueur", "trop long", "trop court"],
}
ASPECT_PATTERNS = {
    aspect: re.compile(r"\b(?:" + "|".join(words) + r")\w*", re.IGNORECASE)
    for aspect, words in ASPECT_KEYWORDS.items()
}

# Sentiment lexicon: stems match the start of a word, exact words match the whole word
POSITIVE_STEMS = (
    "excellen", "magnifi", "géni", "superb", "parfai", "ador", "aim", "formidabl", "brillan",
    "réussi", "touchan", "émouvan", "captivan", "prenan", "original", "sublim", "splendid",
    "agréabl", "drôle", "amusan", "talent", "convaincan", "mémorabl", "remarquabl", "intens",
    "savoureu", "chef", "bravo", "fascinan", "jouissi", "ravi", "surprenan", "maîtris",
    "poétiq", "délicat", "fidèle", "efficace", "somptueu",
)
POSITIVE_WORDS = {"bon", "bonne", "bons", "bien", "beau", "belle", "beaux", "top", "fort", "forte"}
NEGATIVE_STEMS = (
    "mauvai", "médiocr", "ennuy", "décevan", "déçu", "déception", "navran", "faibl", "pauvre",
    "raté", "lourd", "insupportabl", "horrib", "affreu", "pitoyabl", "ridicul", "fade", "creux",
    "interminabl", "bête", "débil", "daube", "catastroph", "laid", "dommage", "grossi",
    "caricatur", "prévisibl", "poncif", "niais", "banal", "agaçan", "pénibl", "insipid",
    "désastr", "gâchis", "incohéren", "confus", "insignifian", "fastidieu", "artificiel",
    "superficiel", "nunuche", "trash", "grotesq", "stupid", "bâclé", "pompeu", "prétentieu",
)
NEGATIVE_WORDS = {"nul", "nulle", "pire", "mal", "plat", "plate", "lent", "lente", "long",
                  "longue", "longs", "bof", "flop", "vide", "vain"}
NEGATIONS = {"pas", "ne", "n", "jamais", "aucun", "aucune", "sans", "ni"}

# Split on sentence ends and contrast words so each clause carries one opinion
SPLIT_PATTERN = re.compile(
    r"(?<=[.!?…;])\s+|\s+(?:mais|cependant|pourtant|toutefois|sauf|en revanche)\s+",
    re.IGNORECASE,
)


def split_clauses(text):
    return [c.strip() for c in SPLIT_PATTERN.split(text) if len(c.strip()) > 3]


def clause_sentiment(clause):
    """Lexicon score with simple negation handling (negator within the 3 previous words)."""
    tokens = re.findall(r"\w+", clause.lower())
    score = 0
    for i, token in enumerate(tokens):
        if token in POSITIVE_WORDS or token.startswith(POSITIVE_STEMS):
            value = 1
        elif token in NEGATIVE_WORDS or token.startswith(NEGATIVE_STEMS):
            value = -1
        else:
            continue
        if any(t in NEGATIONS for t in tokens[max(0, i - 3):i]):
            value = -value
        score += value
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


def baseline_predict(df):
    """Keyword baseline. df needs the columns review_id and review."""
    rows = []
    for r in df.itertuples():
        for clause in split_clauses(r.review):
            sentiment = clause_sentiment(clause)
            for aspect, pattern in ASPECT_PATTERNS.items():
                if pattern.search(clause):
                    rows.append({"review_id": r.review_id, "aspect": aspect,
                                 "sentiment": sentiment, "evidence": clause})
    return pd.DataFrame(rows, columns=COLS + ["evidence"]).drop_duplicates(subset=COLS)


# ------------------------------------------------------------------ LLM extraction
class Opinion(BaseModel):
    aspect: Literal["scenario", "acteurs", "realisation", "musique", "image", "duree"]
    sentiment: Literal["positive", "negative", "neutral"]
    evidence: str


class ReviewOpinions(BaseModel):
    opinions: list[Opinion]


SYSTEM_PROMPT = """You analyse French movie reviews. Extract each opinion about one of these aspects:
- scenario: story, plot, script, dialogues, ending
- acteurs: actors, acting, characters
- realisation: direction, pacing, editing, camera work
- musique: soundtrack, songs
- image: photography, sets, visual effects, animation
- duree: the length of the film only (too long, too short)
Sentiment: positive, negative or neutral.
Rules: only aspects explicitly mentioned; one item per opinion; the evidence is a short exact quote from the review; never invent a quote; if nothing matches return an empty list."""

FEW_SHOT_EXAMPLES = [
    ("Un scénario prenant, mais la bande-son est trop envahissante.",
     [("scenario", "positive", "Un scénario prenant"),
      ("musique", "negative", "la bande-son est trop envahissante")]),
    ("Photographie magnifique, mais le film est interminable et les acteurs sont fades.",
     [("image", "positive", "Photographie magnifique"),
      ("duree", "negative", "le film est interminable"),
      ("acteurs", "negative", "les acteurs sont fades")]),
    ("J'ai vu ce film hier soir avec des amis.", []),
]


def build_messages(review, few_shot):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot:
        for text, opinions in FEW_SHOT_EXAMPLES:
            answer = {"opinions": [dict(aspect=a, sentiment=s, evidence=e) for a, s, e in opinions]}
            messages.append({"role": "user", "content": text})
            messages.append({"role": "assistant", "content": ReviewOpinions(**answer).model_dump_json()})
    messages.append({"role": "user", "content": review})
    return messages


def extract(review, few_shot=True, model=MODEL_NAME, retries=2):
    """Return the validated opinions of one review as a list of dicts."""
    text = normalize(review)
    for _ in range(retries):
        try:
            response = ollama.chat(
                model=model,
                messages=build_messages(review, few_shot),
                format=ReviewOpinions.model_json_schema(),
                options={"temperature": 0, "num_predict": 300},
            )
            parsed = ReviewOpinions.model_validate_json(response["message"]["content"])
            # Drop hallucinated opinions: the evidence must be a quote from the review
            return [op.model_dump() for op in parsed.opinions
                    if op.evidence.strip() and normalize(op.evidence) in text]
        except ValidationError:
            continue
    return []


def run_llm(df, few_shot=True, model=MODEL_NAME):
    """Run the LLM on every review. df needs the columns review_id and review."""
    rows = []
    for i, r in enumerate(df.itertuples(), 1):
        rows += [{"review_id": r.review_id, **op} for op in extract(r.review, few_shot, model)]
        if i % 10 == 0:
            print(f"{i}/{len(df)} reviews processed")
    return pd.DataFrame(rows, columns=COLS + ["evidence"]).drop_duplicates(subset=COLS)


# ------------------------------------------------------------------ evaluation
def load_gold(data_dir):
    """Manual annotations without the 'autre' aspect."""
    gold = pd.read_csv(data_dir / "ground_truth_50.csv")
    return gold[gold["aspect"].isin(ASPECTS)].drop_duplicates(subset=COLS)


def _indicator(frame, review_ids, level):
    # One row per review, one column per aspect (or per aspect/sentiment pair)
    columns = ASPECTS if level == "aspect" else [(a, s) for a in ASPECTS for s in SENTIMENTS]
    row = {rid: i for i, rid in enumerate(review_ids)}
    col = {c: j for j, c in enumerate(columns)}
    frame = frame[frame["aspect"].isin(ASPECTS) & frame["review_id"].isin(row)]
    matrix = np.zeros((len(row), len(columns)), dtype=int)
    for r in frame.itertuples():
        key = r.aspect if level == "aspect" else (r.aspect, r.sentiment)
        matrix[row[r.review_id], col[key]] = 1
    return matrix


def evaluate(pred, gold, review_ids):
    """Precision, recall and F1 overall ("ALL") and per aspect, at two levels:
    'aspect' (is the aspect detected?) and 'aspect+sentiment' (right sentiment too?)."""
    review_ids = list(review_ids)
    rows = []
    for level in ("aspect", "aspect+sentiment"):
        y_true = _indicator(gold, review_ids, level)
        y_pred = _indicator(pred, review_ids, level)
        width = 1 if level == "aspect" else len(SENTIMENTS)
        groups = [("ALL", list(range(y_true.shape[1])))] + [
            (aspect, list(range(k * width, (k + 1) * width))) for k, aspect in enumerate(ASPECTS)
        ]
        for name, cols in groups:
            yt, yp = y_true[:, cols].ravel(), y_pred[:, cols].ravel()
            p, r, f, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
            rows.append({"aspect": name, "level": level, "precision": p, "recall": r,
                         "f1": f, "support": int(yt.sum())})
    return pd.DataFrame(rows)
