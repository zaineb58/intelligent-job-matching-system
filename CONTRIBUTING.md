# Contributing

Thank you for helping improve this demonstration.

## Development setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest
python scripts/run_evaluation.py
```

On Linux/macOS, replace activation with `source .venv/bin/activate`.

## Guidelines

- Keep changes small and focused.
- Add or update unit tests for behavior changes.
- Keep example data clearly labeled as fictional.
- Do not add fake model predictions or fabricated metrics.
- Run the unit tests and evaluation script before submitting a pull request.
- Explain any behavior or score changes in the README and relevant documentation.
