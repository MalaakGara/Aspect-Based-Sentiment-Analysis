# Aspect-Based Sentiment Analysis of Movie Reviews

This project analyses French movie reviews from Allociné. For each review it finds the aspects mentioned (story, actors, direction, music, image, length) and the sentiment about each one (positive, negative, neutral).

Two methods are compared: a keyword baseline and a local LLM (Ollama). The results are shown in a Streamlit dashboard.

## Aspects

- scenario: story, plot, script, ending
- acteurs: acting, characters
- realisation: direction, pacing, editing
- musique: soundtrack, songs
- image: photography, sets, effects
- duree: length of the film
- autre: other opinions (annotated but not evaluated)

## Data

- Source: `tblard/allocine` on Hugging Face
- 300 reviews, balanced (150 positive, 150 negative)
- 50 reviews annotated by hand (aspect, sentiment, evidence) to evaluate the methods

## Project structure

```
absa_utils.py       shared code (cleaning, baseline, LLM, evaluation)
app.py              Streamlit dashboard
requirements.txt
notebooks/          the 5 notebooks
data/               data and results
```

## Installation

You need Python 3.10 or newer and [Ollama](https://ollama.com).

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.1:8b
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

## Usage

Run the notebooks in this order:

1. `01_dataset_exploration`: load, clean and sample the data, check the annotations
2. `02_baseline_keywords`: keyword baseline
3. `03_llm_extraction_ollama`: LLM extraction
4. `04_comparison`: precision, recall and F1, error analysis
5. `05_full_analysis`: run the best method on the 300 reviews

Then start the dashboard:

```bash
streamlit run app.py
```

Ollama must be running for the LLM notebooks and for the "Try a review" tab.

## Results

Evaluated on the 50 annotated reviews.

| System | Aspect F1 | Aspect + sentiment F1 |
|---|---|---|
| Keyword baseline | 0.756 | 0.465 |
| LLM zero-shot | see notebook 04 | see notebook 04 |
| LLM few-shot | see notebook 04 | see notebook 04 |

All scores are saved in `data/evaluation_results.csv`.

## Limitations

- Only 50 annotated reviews, by one annotator
- The dataset has no film titles, so the dashboard compares positive and negative reviews instead of films
- LLM results can vary with the model and the prompt
