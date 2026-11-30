# AI Layoff Claims Analysis

**CSC 405 Final Project — Christopher Roan**

## Objective

What distinguishes layoffs that employers themselves attribute to AI from layoffs that only
outside sources blame on AI? Can a model tell them apart using the event's sector, country,
timing, size, affected job families, and the language of the reported claim?

## Dataset

**AI Layoffs Register 2023–2026, Every Row Sourced** (AI Layoffs Index, methodology v1.36)
<https://www.kaggle.com/datasets/ailayoffs/ai-layoffs-register-2023-2026-every-row-sourced>

The October 26, 2026 snapshot (341 rows × 20 columns) is saved in `data/` so the analysis is
reproducible even as the source is updated.

The label `employer_attributed` is 1 when the employer itself named AI as a reason
(explicit or mixed attribution, 235 cuts) and 0 when only outside sources blamed AI
(85 cuts). The 21 rows that are statements rather than layoffs are set aside.

## Repository structure

```
data/
  ai-layoffs-register.csv      dataset snapshot (raw, never edited)
  sector_map.json              final sector grouping (Gemini draft, reviewed and modified)
  sector_map_ai_draft.json     Gemini's unedited sector draft, kept for comparison
src/
  app.py        Streamlit report (the final report is a PDF export of this page)
  cleaning.py   loading, labeling, feature engineering, missing values, outlier flags
  stats.py      descriptive statistics and hypothesis tests
  eda.py        exploratory charts
  models.py     baseline and advanced models, cross-validation, feature importance
  llm.py        LangChain + Gemini layer: decision prompts, AI log, live assistant
ai_log.json     every AI prompt, response, and accepted/modified/rejected verdict
figures/        charts saved by the scripts
report/         PDF export of the Streamlit report
```

## How to run

Requires Python 3.11 or newer.

1. **Clone and install**

   ```bash
   git clone https://github.com/CRoan3/CSC-405-Final-Project-AI-Layoff-Claims-Analysis.git
   cd CSC-405-Final-Project-AI-Layoff-Claims-Analysis
   pip install -r requirements.txt
   ```

2. **(Optional) Add a Gemini API key.** Copy `.env.example` to `.env` and replace the
   placeholder with your own key from <https://aistudio.google.com/apikey>. `.env` is
   git-ignored, so the key is never committed.

3. **Start the report**

   ```bash
   python -m streamlit run src/app.py
   ```

   It opens at <http://localhost:8501>. The first load takes about a minute while the
   models are cross-validated; after that the results are cached.

### Reproducibility without an API key

Everything except the live "Ask Gemini" box runs without a key. Cleaning, tests, and
models are deterministic (fixed seed `405`), and the AI-assisted decisions are read from
`ai_log.json`, which stores each prompt, Gemini's response, and my verdict. A key is only
needed to ask new questions or to re-run a logged decision. Gemini's answers can vary
between runs, so re-running a decision may give slightly different wording. The final
choices are saved in the repository (for example `data/sector_map.json`), so the
analysis itself does not change.

### Running the pieces from the command line

```bash
python src/cleaning.py    # cleaning summary and missing-value table
python src/stats.py       # all hypothesis tests
python src/eda.py         # regenerate exploratory figures in figures/
python src/models.py      # cross-validated model results and model figures
python src/llm.py list                 # AI decisions and their verdicts
python src/llm.py run <id> --force     # re-run one decision (needs a key)
```
