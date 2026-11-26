# Aspect-Based Sentiment Analysis of Allociné Movie Reviews

## 1. Data and preprocessing
- Source: `tblard/allocine` (Hugging Face), balanced sample of 300 reviews (150 positive, 150 negative, seed 42).
- Cleaning: URL, HTML tag and emoji removal; apostrophe, repeated punctuation and whitespace normalization.
- 50 reviews manually annotated (aspect, sentiment, evidence quote).

## 2. Aspects
| Aspect | Covers |
|---|---|
| scenario | story, plot, script, dialogues, ending |
| acteurs | acting, characters, casting |
| realisation | direction, pacing, editing |
| musique | soundtrack, songs |
| image | photography, sets, effects, animation |
| duree | film length |
| autre | other opinions (annotated, not evaluated) |

Sentiments: positive, negative, neutral.

## 3. Annotation guidelines
- One row per (aspect, sentiment) opinion; an aspect can appear twice with opposite sentiments.
- Evidence is a short quote from the review.
- Only explicitly mentioned aspects are annotated.

## 4. Methods
- **Baseline:** aspect keywords, clause splitting on contrast words, sentiment lexicon with negation handling.
- **LLM (Ollama, `llama3.1:8b`):** system prompt, JSON schema enforced by pydantic, zero-shot and few-shot, evidence must be a quote from the review.

## 5. Evaluation
Precision, recall and F1 (scikit-learn) on the 50 annotated reviews, overall and per aspect, at two levels: aspect detection, and aspect + sentiment.

| System | Aspect F1 | Aspect + sentiment F1 |
|---|---|---|
| Baseline | TODO | TODO |
| LLM zero-shot | TODO | TODO |
| LLM few-shot | TODO | TODO |

(Values: `data/evaluation_results.csv`.)

## 6. Error analysis
TODO (from notebook 04: false positives, false negatives, wrong sentiment).

## 7. Dashboard
Streamlit app (`streamlit run app.py`): sentiment distribution per aspect, group comparison, evaluation results, live LLM analysis.

## 8. Limitations
- Only 50 annotated reviews, one annotator.
- Small local model, sensitive to the prompt.
- No film titles in the dataset: groups are the original review labels.
