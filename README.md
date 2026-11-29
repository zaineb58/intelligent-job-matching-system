# Intelligent Job Matching System

I completed this project as an end-to-end exploration of how NLP techniques
can help someone compare a CV with job descriptions and spot skills they may
want to develop. The finished Streamlit application runs locally and makes its
matching logic easy to inspect.

The main workflow, both matching approaches, sample data, ranking evaluation,
documentation, and tests are implemented. The included sample data is
fictional and intentionally small, so this is a completed demo rather than a
production hiring system.

The recommendations are for exploration only. A match score is not a
probability of getting hired, and this project should not be used to make
automated hiring decisions.

## What it does

- Accepts a text-based PDF CV, extracts its text, and lets you review it.
- Finds skills with a small, visible phrase dictionary. You can edit the
  detected skills and add skills that are not in the dictionary.
- Ranks the included sample jobs using TF-IDF or Sentence Transformer
  embeddings.
- Shows the score components, relevant skills, and missing required and
  optional skills for each job.
- Filters results by job category and experience level.
- Evaluates both matching methods against a small set of manually labeled
  examples.

## Run it locally

You will need Python 3.11 or newer. From the project directory, create and
activate a virtual environment, then install the project:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

For the checked-in dependency set, install with:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Start the app:

```powershell
streamlit run app.py
```

Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
streamlit run app.py
```

The application requires Python 3.11. The evaluated code uses the fixed seed
`42` where randomness is supported. The label and job files are local inputs;
no API keys or external job-service credentials are required.

The first semantic matching run downloads
`sentence-transformers/all-MiniLM-L6-v2`; TF-IDF does not need that model
download. The skill detector uses spaCy's tokenizer and the project's own
dictionary, so it does not need a separate spaCy language model. Scanned,
image-only PDFs are not OCR-processed.

## Tests and evaluation

```powershell
python -m pytest
python scripts/run_evaluation.py
```

The evaluation script calculates Precision@K, Recall@K, and MRR for both
methods and updates [`docs/model_comparison.md`](docs/model_comparison.md) with
the results. The checked-in report was generated using the sample data in this
repository; rerun the script to reproduce it.

## How matching works

For each job, the ranking score combines text similarity (65%) with coverage
of required skills (35%). TF-IDF and embedding similarity are calculated
separately, while the required-skill component makes exact skill matches
visible in either ranking. This is a simple, explainable baseline, not a
trained hiring model.

The checked-in evaluation set is very small and uses synthetic CV profiles,
fictional jobs, and manually assigned relevance labels. In my run, both
approaches reached Precision@3 of 0.778, Recall@3 of 0.889, and MRR of 1.000.
That result only describes this demo dataset; it is not evidence that the two
methods are equivalent or that either predicts hiring outcomes.

## Project layout

```text
app.py                       Streamlit interface
src/cv_parser.py             PDF text extraction
src/skill_extractor.py       Transparent skill dictionary and matching
src/job_loader.py            Job CSV loading and validation
src/matching.py              TF-IDF and embedding rankings
src/evaluation.py            Precision@K, Recall@K, and MRR
data/jobs.csv                Fictional sample jobs
data/relevance_labels.csv    Small labeled evaluation set
scripts/run_evaluation.py    Reproduce the model comparison
tests/                       Focused unit tests
docs/                        Dataset, architecture, and evaluation notes
```

## Data and limitations

I created the job descriptions and relevance examples as fictional sample data;
they are not live vacancies or copied job postings. The skill dictionary does
not cover every skill or variation in wording. CV text extraction can also miss
information, which is why the app lets you review the extracted text and edit
the skills before matching.

Scores and skill gaps can help structure a job search, but they are imperfect
signals. Please review the original job description and use your own judgment.
The tool does not infer personal characteristics beyond the CV information
provided.

More detail is in [`docs/data.md`](docs/data.md) and
[`docs/architecture.md`](docs/architecture.md).

## Repository maintenance

Use [`CONTRIBUTING.md`](CONTRIBUTING.md) for development setup and contribution
guidelines. The MIT [`LICENSE`](LICENSE) applies to the repository. A
screenshot is not bundled because the interface depends on a local PDF chosen
by the user and such a PDF is not part of the sample dataset.
