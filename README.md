# Smart Price Intelligence System

End-to-end e-commerce data project: scrape → clean → explore → engineer features → train a model → ship a dashboard. Built across seven steps; all source is in `src/`, the dashboard is in `app/`, and the deployment files are at the repo root.

---

## File structure

```
project/
├── .gitignore
├── .python-version              # 3.11 — both Streamlit Cloud and Render read this
├── README.md                    # you are here
├── requirements.txt             # cloud-trimmed; no xgboost, no plotting libs
├── render.yaml                  # Render blueprint
├── Procfile                     # Render fallback (used if no render.yaml)
├── Dockerfile                   # Optional, for Fly.io / Cloud Run / VPS
│
├── .streamlit/
│   └── config.toml              # theme + server settings
│
├── app/
│   ├── streamlit_app.py         # the dashboard
│   └── test_dashboard.py        # AppTest validation, no browser needed
│
├── src/
│   ├── scraper.py               # books.toscrape scraper
│   ├── preprocessing.py         # data cleaning
│   ├── features.py              # feature engineering (books + ecommerce schemas)
│   ├── model.py                 # Olist ML pipeline + predict_single()
│   └── test_*.py                # unit + integration tests
│
├── notebooks/
│   ├── eda.py                   # exploratory analysis
│   └── figures/                 # generated plots (gitignored)
│
├── scripts/
│   └── train_lite_model.py      # produces a deploy-friendly model bundle
│
├── data/
│   └── sample/
│       └── sample_products.csv  # tiny demo data shipped with the repo
│
└── artifacts/
    └── olist_model_lite.joblib  # small pre-trained bundle (commit this)
```

The `data/olist/` directory and `artifacts/olist_model.joblib` are **not** committed (see `.gitignore`). The deployed app gracefully falls back to the sample data + lite model if they're absent.

---

## Local development

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Plus dev tools (matplotlib, scipy, xgboost, requests, beautifulsoup4) for
# running the full pipeline locally:
pip install matplotlib seaborn scipy xgboost requests beautifulsoup4

# 2. Run the pipeline (each step independent)
python src/scraper.py --out data/raw_products.csv
python src/preprocessing.py
python src/features.py
python notebooks/eda.py

# 3. Train the model. Download Olist from
#    https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
#    and unzip into data/olist/
python src/model.py --data-dir data/olist --regime order_time \
                    --save artifacts/olist_model.joblib

# 4. Train the deploy-friendly lite version (smaller, fits in GitHub):
python scripts/train_lite_model.py --data-dir data/olist

# 5. Launch the dashboard
streamlit run app/streamlit_app.py
```

---

## Deployment

Two free options. **Streamlit Community Cloud is easier; Render gives you more control** (custom domains, env vars, container option).

Both require:
- Public GitHub repo
- The lite model bundle committed (`artifacts/olist_model_lite.joblib`, ~0.3-50 MB)
- The sample dataset committed (`data/sample/sample_products.csv`)

### Option A: Streamlit Community Cloud (recommended)

**1. Push to GitHub.**

```bash
git init
git add .
git commit -m "Initial deploy"
git remote add origin git@github.com:<user>/<repo>.git
git push -u origin main
```

**2. Go to https://share.streamlit.io and click "New app".**

**3. Fill in the form:**
- Repository: `<user>/<repo>`
- Branch: `main`
- Main file path: `app/streamlit_app.py`
- (Advanced) Python version: 3.11 — should auto-pick from `.python-version`

**4. Click Deploy.** First build takes 3-5 minutes. The URL will be `https://<app-name>.streamlit.app`.

**Notes:**
- Apps sleep after **12 hours of inactivity**. First request after sleep takes ~30 seconds to wake up.
- Logs are visible from the app menu (lower-right gear icon → "Manage app").
- For private repos you need the `repo` GitHub OAuth scope.
- If your model bundle is >100 MB you cannot use this path — see "Big artifacts" below.

### Option B: Render

**1. Push to GitHub** (same as above).

**2. Go to https://dashboard.render.com and click "New +" → "Blueprint".**

**3. Connect your repo.** Render reads `render.yaml` and creates the service automatically. Defaults are tuned for free tier (`plan: free`, region Frankfurt).

**4. Click Apply.** First build takes 5-10 minutes. The URL will be `https://smart-price-intel-<id>.onrender.com`.

**Notes:**
- Render free tier sleeps after **15 minutes of idle**. First request after sleep takes 30+ seconds.
- 750 hours/month included; the project uses ~720 hrs if always-on, so keep one service free.
- To prevent sleep, set up an UptimeRobot ping every 10 minutes against `/_stcore/health`. Free, reliable.
- Custom domain: free, set up under Settings → Custom Domain.

### Option C: Docker (anywhere)

```bash
docker build -t price-intel .
docker run -p 8501:8501 price-intel
# Open http://localhost:8501
```

Push to a registry and deploy on Fly.io, Railway, Cloud Run, or any VPS that runs containers.

---

## Big artifacts: model >100 MB

If your trained model exceeds GitHub's 100 MB hard limit, you have three options:

**1. Train a smaller model** — `scripts/train_lite_model.py` already drops `n_estimators=200, max_depth=12` to `n_estimators=80, max_depth=8`. Push it further if needed (e.g. `n_estimators=40`). On synthetic data this gave 0.3 MB; expect 5-30 MB on real Olist.

**2. Git LFS** — track the file with `git lfs track "*.joblib"`, commit, push. Streamlit Cloud and Render both support LFS automatically. You get 1 GB free LFS storage on GitHub.

**3. Fetch from cloud storage at first run** — host the model on Hugging Face Hub (free, no auth needed for public repos) or any HTTPS URL. Add to `streamlit_app.py`:

```python
import os, urllib.request
MODEL_URL = os.environ.get("MODEL_URL")
LOCAL_PATH = "artifacts/olist_model.joblib"
if MODEL_URL and not Path(LOCAL_PATH).exists():
    Path(LOCAL_PATH).parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, LOCAL_PATH)
```

Then set `MODEL_URL` in Render's env vars or Streamlit Cloud's Secrets. The model downloads once per cold-start and is cached for the session.

---

## Common gotchas

- **`ModuleNotFoundError: No module named 'model'`** — the dashboard imports `model.py` from `src/`. The app prepends `src/` to `sys.path` automatically, but only if the project root is the working directory. Streamlit Cloud and Render both run from the repo root, so this works. Locally, run `streamlit run app/streamlit_app.py` from the repo root, not from inside `app/`.

- **`File not found: data/clean_products.csv`** — expected on first deploy. The app falls back to `data/sample/sample_products.csv`. If neither exists, the explorer tabs show a helpful prompt.

- **Predictor tab disabled** — happens if no `.joblib` bundle is committed. Run `python scripts/train_lite_model.py` and commit `artifacts/olist_model_lite.joblib`.

- **Slow first load (30+ sec)** — both free tiers sleep aggressively. This is normal; subsequent requests are fast. For paid demos, upgrade to a $7/mo Render plan or use Streamlit's "good for the world" form.

- **Streamlit version mismatch warnings** — `requirements.txt` doesn't pin Streamlit, so cloud picks the latest. If a future breaking change lands, pin a known-good version: `streamlit==1.56`.

- **Out of memory on free tier** — both platforms cap at ~1 GB. The lite model + small sample fit easily. If you load the full Olist CSV (~120 MB), the app may OOM under load. Use the sample data path or fetch on-demand.

---

## Tests

Every step has a test that runs without external data:

```bash
python src/test_scraper.py         # parser fixtures
python src/test_preprocessing.py   # synthetic dirty data
python src/test_features.py        # both schemas
python src/test_model.py           # synthesizes Olist tables, runs full pipeline
python app/test_dashboard.py       # AppTest, no browser
python notebooks/test_eda.py       # synthesizes book data, runs EDA
```

All pass without network access or downloaded datasets.
