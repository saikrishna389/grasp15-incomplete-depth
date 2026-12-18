# Phase 2 submission guide (step by step, for macOS)

Deadline: **22 December 2026, 22:59**. Only ONE of you submits on Teams.
Allow about 3 hours of computer time for step 3 (training), so start it early.

---

## Step 1: Unpack the new project folder

1. Download `grasp15_phase2_repo.zip` and double-click it. You get a folder `grasp15-incomplete-depth`.
2. Move that folder to `~/Downloads/`.
3. Copy your Cornell data into it (it is not in the zip). In Terminal:

```bash
cd ~/Downloads/grasp15-incomplete-depth
cp -R ~/Downloads/grasp15/data/cornell data/
ls data/cornell | head        # you should see 01 02 03 ... and z.txt
```

## Step 2: Put in your names and usernames

Open these files in a text editor and replace every placeholder:

| Placeholder | Replace with | Files |
|---|---|---|
| `Sai Krishna Nadakuduru`, `Uttam Muthukrishnan` | your two full names | `LICENSE`, `docs/Phase2_Proposal.docx` (title page; the copy `Phase2_Proposal.docx` next to this guide is the same file, so edit only the one in `docs/`) |
| `Nadakuduru`, `Sai Krishna`, `PARTNER-...` | names, split | `CITATION.cff`, `.zenodo.json` |
| `saikrishna389` | your GitHub username | `README.md`, `CITATION.cff`, `notebooks/grasp15_phase2.ipynb` (cell 2, `REPO_URL`), proposal |
| `Krishna389` | your Kaggle username | `README.md`, proposal |

To check that none are left:

```bash
grep -rn "YOUR-\|PARTNER-" --include="*.md" --include="*.cff" --include="*.json" --include="*.ipynb" --include="LICENSE" .
```

(The DOI `XXXXXXX` is filled in at Step 5.)

## Step 3: Run the notebook on your Mac (creates all figures)

```bash
cd ~/Downloads/grasp15-incomplete-depth
source ~/.venv/bin/activate
pip install -r requirements.txt
```

**3a. Short test run first** (about 5 to 15 minutes on the real data; checks that everything works, numbers are meaningless):

```bash
GRASP15_FAST=1 jupyter nbconvert --to notebook --execute notebooks/grasp15_phase2.ipynb --output /tmp/test_run.ipynb
```

If it ends without a red error, delete the test results: `rm -rf figures/*.png outputs`

**3b. The real run** (about 2–3 hours: 4 classifiers + 3 detectors). Keep the laptop plugged in and awake:

```bash
caffeinate -i jupyter nbconvert --to notebook --execute notebooks/grasp15_phase2.ipynb --inplace --ExecutePreprocessor.timeout=-1
```

When it finishes, the notebook file contains all outputs, `figures/` holds 16 PNG figures and `outputs/` holds the tables (CSV) and the model checkpoints (`.pt`). The CSV tables go to GitHub; the checkpoints are too large and are skipped automatically by `.gitignore`.
You can open the notebook to look at the results with `jupyter notebook notebooks/grasp15_phase2.ipynb`.

The first run downloads the ImageNet ResNet-18 weights (45 MB), so you need internet.

## Step 4: Publish on GitHub (public)

1. Go to <https://github.com/new>. Repository name: `grasp15-incomplete-depth`. Choose **Public**. Do **not** tick "Add a README" (we already have one). Click **Create repository**.
2. In Terminal:

```bash
cd ~/Downloads/grasp15-incomplete-depth
git init
git add .
git commit -m "Phase 2: proposal, code, notebook and results"
git branch -M main
git remote add origin https://github.com/saikrishna389/grasp15-incomplete-depth.git
git push -u origin main
```

3. When git asks for a password, paste a **personal access token**, not your GitHub password:
   <https://github.com/settings/tokens> → *Generate new token (classic)* → tick **repo** → *Generate* → copy it.
4. Refresh the GitHub page. You should see the README with the results table and figure.

The data folder (except `data/z.txt`), checkpoints (`*.pt`) and cache are excluded on purpose by `.gitignore` (too large; the dataset is linked instead).

## Step 5: Get a Zenodo DOI

1. Go to <https://zenodo.org> → **Log in** → **Log in with GitHub** and authorise.
2. Top right menu (your email) → **GitHub**. Click **Sync now** and find `grasp15-incomplete-depth`. Flip its switch to **On**.
3. Back on GitHub, open your repository → **Releases** (right side) → **Create a new release**.
   * *Choose a tag*: type `v1.0.0` → *Create new tag*.
   * Title: `v1.0.0 - Phase 2 submission`. Click **Publish release**.
4. Wait 1–5 minutes, then reload the Zenodo GitHub page. Your repository shows a **DOI badge** like `10.5281/zenodo.1234567`. Click it and copy the DOI link `https://doi.org/10.5281/zenodo.1234567`.
5. Put the number into `README.md` (replace both `XXXXXXX`) and the proposal, then:

```bash
git add README.md docs/Phase2_Proposal.docx
git commit -m "Add Zenodo DOI"
git push
```

(Zenodo uses `.zenodo.json` for the title, authors and licence, which is why the names in Step 2 matter.)

## Step 6: Kaggle notebook

1. <https://www.kaggle.com> → sign in → **Create** → **New Notebook**.
2. **File → Import Notebook** → tab **GitHub** → paste `saikrishna389/grasp15-incomplete-depth` → pick `notebooks/grasp15_phase2.ipynb` → **Import**.
   (Or: choose *File* and upload `notebooks/grasp15_phase2.ipynb` from your Mac.)
3. Right panel → **Add Input** → search `cornell-grasp` by *oneoneliu* → **Add**.
4. Right panel → **Settings**: *Accelerator* → **GPU T4 x2** (or P100); *Internet* → **On**. Internet needs a phone-verified Kaggle account (Kaggle asks you once).
5. Check that the `REPO_URL` in the second code cell points to your GitHub repository.
6. Top right **Save Version** → **Save & Run All (Commit)**. It runs in the background (about 1–2 hours).
7. When it is done, open the notebook → **Share** → **Public**. Copy the link (`https://www.kaggle.com/code/...`).

If Kaggle runs out of time or has a problem, it is fine to submit the GitHub notebook that you ran on your Mac (it contains all outputs); the Kaggle link is "if applicable".

## Step 7: Submit on Teams (only one of you)

**Title:** `Phase 2 - Proposal and Code Implementation - Your Name`

Materials:

1. Proposal: `docs/Phase2_Proposal.docx` (export to PDF in Word if you prefer: *File → Save As → PDF*)
2. GitHub link: `https://github.com/saikrishna389/grasp15-incomplete-depth`
3. Kaggle link: `https://www.kaggle.com/code/Krishna389/...`
4. Zenodo DOI: `https://doi.org/10.5281/zenodo.XXXXXXX`
5. README, LICENSE, CITATION.cff, folders: already in the repository
6. Code: the repository (you can also attach the zip from GitHub: *Code → Download ZIP*)

## If you are a Software Engineering (SE) student: front end

```bash
pip install gradio
python app/app.py --ckpt outputs/det_CNN_RGB-Dmask.pt
```

Open <http://127.0.0.1:7860>, upload e.g. `data/cornell/01/pcd0100r.png` and its depth file, move the slider and take screenshots for your report.
