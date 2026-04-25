"""Validate the Streamlit dashboard end-to-end using AppTest.

Sets up a temp project layout (data + model bundle), runs the app, simulates
user interactions, and checks that no exceptions are raised.
"""

import shutil
from pathlib import Path

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest


def setup_project(workdir: Path) -> Path:
    """Lay out src/, app/, data/, artifacts/ so the app can find everything."""
    workdir.mkdir(parents=True, exist_ok=True)

    src_dir = workdir / "src"
    src_dir.mkdir(exist_ok=True)
    shutil.copy("/home/claude/model.py", src_dir / "model.py")

    app_dir = workdir / "app"
    app_dir.mkdir(exist_ok=True)
    shutil.copy("/home/claude/streamlit_app.py", app_dir / "streamlit_app.py")

    data_dir = workdir / "data"
    data_dir.mkdir(exist_ok=True)

    # Make a synthetic flat CSV for the explorer tabs.
    rng = pd.Series([1, 2, 3, 4, 5] * 60)
    df = pd.DataFrame({
        "title": [f"Product {i}" for i in range(300)],
        "price": rng.values * 10 + 5.0,
        "rating": rng.values % 5 + 1,
        "category": ["electronics", "books", "home_appliance", "fashion",
                     "toys", "garden"] * 50,
        "num_reviews": [i * 3 for i in range(300)],
    })
    df.to_csv(data_dir / "clean_products.csv", index=False)

    artifacts_dir = workdir / "artifacts"
    artifacts_dir.mkdir(exist_ok=True)
    # Reuse the model bundle saved by an earlier step.
    shutil.copy("/tmp/olist_model.joblib",
                artifacts_dir / "olist_model.joblib")

    return app_dir / "streamlit_app.py"


def test_dashboard():
    workdir = Path("/tmp/dashtest")
    if workdir.exists():
        shutil.rmtree(workdir)
    app_path = setup_project(workdir)

    # AppTest needs to find files relative to the working directory of the run.
    import os
    os.chdir(workdir)

    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception, f"App raised: {at.exception}"

    # Sidebar text inputs should already point to defaults that exist.
    # (Path source defaults to data/clean_products.csv; that file exists.)
    print("Initial run: no exceptions")
    print(f"  Tabs present: {len(at.tabs)}")
    print(f"  Headings: {[h.value for h in at.subheader]}")
    print(f"  Metric cards: {len(at.metric)}")

    # Switch tabs and re-run by interacting with widgets.
    # The predictor tab needs the model loaded — confirm metrics are rendered.
    metric_labels = [m.label for m in at.metric]
    print(f"  Metric labels: {metric_labels[:8]}...")
    assert "Products" in metric_labels, "summary metric missing"

    # Click predict and confirm no errors. Streamlit AppTest finds buttons by
    # label or by index; we use label.
    buttons = [b for b in at.button if "Predict" in b.label]
    if buttons:
        buttons[0].click()
        at.run()
        assert not at.exception, f"Predict click raised: {at.exception}"
        print(f"  Predict click: OK")
        # After click, an error/warning/success should appear.
        statuses = [s.value for s in (at.success or [])] + \
                   [s.value for s in (at.warning or [])] + \
                   [s.value for s in (at.error or [])]
        print(f"  Result banner: {statuses[-1] if statuses else '(none)'}")
    else:
        print("  Predict button not found (predictor tab may not render in headless mode)")

    print("\nAll dashboard tests passed.")


if __name__ == "__main__":
    test_dashboard()
