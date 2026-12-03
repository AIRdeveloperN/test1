#!/usr/bin/env python3
"""One-command verification: environment pins, dataset integrity, DOI split, saved-model metrics.

    python verify.py          (exit code 0 = everything passed)
Read-only: it never rewrites models/ or outputs/.
"""
import hashlib
import json
import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
fails = []


def check(ok, msg, warn=False):
    print(f"[{'OK  ' if ok else ('WARN' if warn else 'FAIL')}] {msg}")
    if not ok and not warn:
        fails.append(msg)


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


# 1. Environment ------------------------------------------------------------------------------
meta = json.loads((ROOT / "models/metadata.json").read_text(encoding="utf-8"))
want_py, have_py = meta["versions"]["python"], ".".join(map(str, sys.version_info[:3]))
same_minor = want_py.split(".")[:2] == have_py.split(".")[:2]
check(same_minor, f"Python {have_py} (models trained on {want_py})")
if same_minor and want_py != have_py:
    check(False, f"Python patch differs (have {have_py}, trained on {want_py})", warn=True)
for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
    m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s#;]+)", line)
    if m:
        check(version(m[1]) == m[2], f"{m[1]}: required {m[2]}, installed {version(m[1])}")
for lib, want in meta["versions"].items():
    if lib != "python":
        check(version(lib) == want, f"models saved with {lib} {want}, installed {version(lib)}")
if fails:
    print(f"\n{len(fails)} environment check(s) failed - create a Python 3.13 venv and "
          "pip install -r requirements.txt before trusting the results below.\n")

# 2. Data, split, models ----------------------------------------------------------------------
try:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import app  # the single-file Streamlit app (importing it does not start the UI)

    csv = ROOT / "data/raw/blended_cement_concrete_database.csv"
    check(hashlib.md5(csv.read_bytes()).hexdigest() == "62de44f8a0f6612d32bb54a676b41c28",
          "dataset MD5 equals the checksum published on Zenodo")
    df = app.load_data()
    check(df.shape == (8979, 17), f"dataset shape {df.shape}")
    dev, test = app.partitions(df)
    sizes = (len(dev), len(dev.drop_duplicates()), len(test))
    check(sizes == (7123, 7063, 1856), f"DOI split sizes {sizes}")
    saved = pd.read_csv(ROOT / "outputs/test_metrics.csv").set_index("model")
    for name in app.MODELS:
        p = app.predict(app.load_model(name), test)
        y = test[app.TARGET]
        got = [mean_squared_error(y, p) ** .5, mean_absolute_error(y, p), r2_score(y, p)]
        want = saved.loc[name, ["test_RMSE_MPa", "test_MAE_MPa", "test_R2"]].astype(float)
        check(bool(np.isfinite(p).all() and np.allclose(got, want, rtol=1e-6)),
              f"{name}: RMSE/MAE/R2 = {[round(g, 4) for g in got]} reproduces saved metrics")
except Exception as exc:  # noqa: BLE001 - report any failure clearly
    check(False, f"data/model checks could not run: {type(exc).__name__}: {exc}")

print()
if fails:
    print(f"VERIFICATION FAILED ({len(fails)} problem(s)).")
    sys.exit(1)
print("ALL CHECKS PASSED.")
