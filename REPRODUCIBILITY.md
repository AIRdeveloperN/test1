# Reproducibility, Git workflow and checklist

## 1. Lock the dependencies (once, needs internet)

`requirements.txt` pins the core stack. For a hash-verified lock of every transitive package:

```powershell
python -m pip install uv
uv pip compile requirements.txt --python-version 3.13 --generate-hashes -o requirements.lock
python -m pip install --require-hashes -r requirements.lock      # test in a throw-away venv
```

Commit `requirements.lock`. The Dockerfile uses it automatically when present. Until you do this, the project is
pinned but **not locked**; say so in your submission.

## 2. Git: first commits (truthful and grouped)

**History must be true.** Never use `--date`, `GIT_AUTHOR_DATE`, history rewriting or scripted fake commits.
If the work existed before Git, the honest history starts today with an import. Replace `[YOUR FULL NAME]` in
`LICENSE` first.

```powershell
git init -b main
git config user.name  "Your Name"
git config user.email "you@example.com"

git add LICENSE .gitignore .gitattributes .python-version .streamlit
git commit -m "chore: add MIT licence, gitignore, gitattributes and Python version pin"

git add data
git commit -m "data: add Blended Cement Concrete Database v1 (CC BY-NC 4.0) with provenance notes"

git add concrete_integrated.ipynb models outputs
git commit -m "feat: add analysis notebook and trained pipelines"

git add app.py verify.py
git commit -m "feat: add Streamlit app and verification script"

git add requirements.txt Dockerfile
git commit -m "build: add pinned requirements and Dockerfile"

git add README.md REPRODUCIBILITY.md
git commit -m "docs: add README and reproducibility guide"

git status          # must be clean
git log --oneline
```

### Push

Create an **empty** repository on GitHub (no README/licence/.gitignore), then:

```powershell
git remote add origin https://github.com/<your-username>/concrete-strength-lab.git
git push -u origin main
```

GitHub does not accept your account password: use a personal access token, `gh auth login`, or an SSH remote.

## 3. Documenting genuine milestones

Commit each milestone **when it really happens**, as its own commit, with the evidence in the message:

| Real event | Commit message (only once true) |
|---|---|
| Fresh Python 3.13 venv installs; `python verify.py` passes | `test: confirm pinned environment and saved models verify on Python 3.13.x (Windows 11)` |
| You ran the app and tested every page/model | `test: manually verify all five pages and three models locally` |
| Changed a pin because something failed | `fix(deps): pin streamlit to X.Y.Z - <what failed>` |
| Generated the lock file | `build: add hash-pinned requirements.lock` |
| Deployed and tested the public URL | `docs: add live deployment URL after testing all pages` |

One logical change per commit; imperative messages (`feat`, `fix`, `docs`, `test`, `build`, `chore`); check
`git diff --stat` before `git add`. Amend only unpushed commits; never force-push published history.
Work done before Git existed belongs in a clearly labelled retrospective table (dates from your own records,
note "recorded retrospectively on <today>"), **not** in fabricated commits.

Tag after the checklist passes on the pushed commit:

```powershell
git tag -a v1.0.0 -m "Final submission: verified reproducible build"
git push origin v1.0.0
```

## 4. Reproducibility checklist (tick on a fresh clone; note date, OS, result)

**Repository and data**
- [ ] `git clone` works; `git status` clean.
- [ ] `git ls-files --eol data/raw/blended_cement_concrete_database.csv` shows `w/crlf` and MD5 is `62de44f8a0f6612d32bb54a676b41c28`.
- [ ] `LICENSE` has your real name; `data/README.md` has source, CC BY-NC 4.0 and citation.
- [ ] No `.venv`, caches, secrets or regenerated plots are tracked (`git ls-files`).

**Environment**
- [ ] `python --version` is 3.13.x.
- [ ] `python -m pip install -r requirements.txt` finishes with no errors; `python -m pip check` is clean.
- [ ] `python verify.py` prints `ALL CHECKS PASSED.`
- [ ] `requirements.lock` generated, committed and installs with `--require-hashes`.
- [ ] `docker build` and `docker run` work (or you state Docker was not tested).

**Notebook and app**
- [ ] Notebook runs top to bottom with no errors; the test metrics regenerated match `outputs/test_metrics.csv` (then `git restore models outputs`).
- [ ] `python -m streamlit run app.py` starts cleanly; all five pages load; each of the 3 models returns a value.
- [ ] Humidity > 100 shows an error; an out-of-range value shows a warning; CSV download works.

**Deployment and record**
- [ ] Public Streamlit URL tested in a private window, then added to the README.
- [ ] History contains only real work; tag `v1.0.0` is on the checked commit.

## 5. Status at hand-off (what was and wasn't run)

Run in the packaging sandbox (Python 3.12, scikit-learn 1.9.1, no Streamlit/Docker/network):
dataset MD5/shape/split checks pass; the edited notebook ran start to finish with no `concrete_features.py` present;
models it saved loaded in `app.py` and reproduced their metrics exactly; every page function in `app.py` ran against
a stand-in for Streamlit; the committed Ridge and Random Forest models load through `app.py` and match their saved metrics.

**Not run:** the real Streamlit UI and `streamlit==1.67.0` itself; the committed HistGradientBoosting model under its
pinned scikit-learn 1.8.0 (it cannot load under 1.9.1 - which is why the pins are exact); the lock file; Docker; deployment.
These are the items in the checklist above.
