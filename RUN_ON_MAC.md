# Run Kepler Candidate Triage on your Mac

Tested with Python 3.12. The pinned packages require **Python 3.12 or newer**
(numpy and scikit-learn need >= 3.12); Python 3.12 or 3.13 is recommended.
The app runs immediately from the included model and data — no download or
training needed for the first run. Works on Apple Silicon (M1/M2/M3/M4).

## Steps

1. Unzip `kepler-candidate-triage-mac.zip` (double-click it in Finder).
   You get a folder named `kepler-candidate-triage`.

2. Open Terminal (Cmd+Space, type "Terminal", Enter) and go into the folder.
   If you unzipped it in Downloads:

   ```bash
   cd ~/Downloads/kepler-candidate-triage
   ```

   (Adjust the path if you unzipped it somewhere else. Tip: type `cd `,
   then drag the folder from Finder into the Terminal window, then Enter.)

3. Check your Python version:

   ```bash
   python3 --version
   ```

   You need 3.12 or newer. If it prints 3.9–3.11, or "command not found",
   install Python 3.12 first — either from https://www.python.org/downloads/
   or, if you use Homebrew:

   ```bash
   brew install python@3.12
   ```

   Then use `python3.12` instead of `python3` in step 4.

4. Create a virtual environment and install the packages (one-time, a few
   minutes; this keeps everything inside the project folder):

   ```bash
   python3 -m venv .venv
   .venv/bin/pip install --upgrade pip
   .venv/bin/pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   .venv/bin/streamlit run app.py
   ```

   Your browser should open automatically. If not, go to
   **http://localhost:8501**

   You will see three pages in the left sidebar: **Ranked queue** (1,977
   candidates with filters), **Candidate detail** (pick a candidate, see its
   probability and what drives the score), and **Methods** (how it works,
   figures, limitations).

6. Stop the app: click back into Terminal and press **Ctrl+C**.

To run it again later, repeat only steps 2 and 5.

## Notebook: run the analysis in VS Code

The project root contains `kepler-candidate-triage.ipynb`, a fully narrated
notebook version of the pipeline (data loading, leakage controls, grouped
validation, LightGBM, calibration, slice analysis, and the ranked candidate
queue), saved with its outputs so you can read the results before running
anything.

1. Finish step 4 above first (the `.venv` install now includes `ipykernel`,
   which VS Code needs to run notebooks with the project environment).
2. Open the `kepler-candidate-triage` folder in VS Code, then open
   `kepler-candidate-triage.ipynb`.
3. Click **Select Kernel** (top right of the notebook) and choose the
   project's `.venv` interpreter. If VS Code prompts you to install
   ipykernel, accept — or run `.venv/bin/pip install ipykernel` in the
   Terminal and reload the window.
4. Click **Run All**. On a fresh unzip the raw data file is not included,
   so the data-loading section downloads the NASA KOI snapshot itself
   (about 12 MB) and caches it in `data/raw/`; after that, runs reuse it.

## Optional: rerun the full pipeline yourself

This re-downloads the NASA table (about 12 MB) and retrains everything,
recreating the model, queue, metrics, and figures:

```bash
.venv/bin/python scripts/run_pipeline.py --force-download
.venv/bin/python -m pytest tests/ -q
```

Without `--force-download`, the pipeline reuses the snapshot in
`data/raw/` if present and downloads it if missing. The zip does not
include the raw 12 MB CSV because the app does not need it; the pipeline
fetches it from the NASA Exoplanet Archive when you ask.

## Optional: light-curve case studies

Phase-folded light-curve figures for three example objects, fetched from
the MAST archive. Needs the raw table, so run the pipeline once first:

```bash
.venv/bin/pip install lightkurve
.venv/bin/python scripts/run_pipeline.py
.venv/bin/python scripts/make_lightcurves.py
```

Then restart the app; the figures appear on the Candidate detail page.

## Troubleshooting

- **"Address already in use" / port 8501 busy:** another Streamlit app is
  running. Stop it with Ctrl+C in its Terminal, or start this one on a
  different port: `.venv/bin/streamlit run app.py --server.port 8502`
  and open http://localhost:8502
- **`python3: command not found` or version too old:** install Python 3.12
  (step 3). macOS's built-in Python is too old for these packages; do not
  try to upgrade it in place.
- **LightGBM install fails:** make sure you are on Python 3.12/3.13 and
  pip is upgraded (step 4). If it still fails, install the OpenMP runtime
  with `brew install libomp`, then rerun the pip install command.
- **`ModuleNotFoundError` when starting the app:** you are probably using
  the system Python instead of the venv. Always start with
  `.venv/bin/streamlit`, from inside the project folder.
- **Browser did not open:** the app is still running; open
  http://localhost:8501 manually. Terminal shows the exact Local URL.
- **Want to start over:** delete the `.venv` folder and redo step 4.
  Nothing is installed outside the project folder.
