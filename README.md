# 👟 SneakCheck — Nike Counterfeit Detector

End-to-end **deep-learning** project that estimates whether a pair of Nike
sneakers (Jordan 1, Dunk, Dunk SB, Air Max, Air Force 1…) is **authentic or
counterfeit** from **several photos**, with **explanatory heatmaps** showing
the suspicious regions — inspired by how professional legit-check apps work
(CheckCheck, Legit App).

> 📓 **Read this first: [FINDINGS.md](FINDINGS.md)** — the investigation notebook
> (confounds, controlled experiments, what the model *really* learns). It is the
> heart of the project.

```
photos (profile, swoosh, labels, sole, box)
        │
        ▼
┌─────────────────────────────────────────────────────┐
│  ImageNet-pretrained CNN backbone (timm)            │
│  EfficientNet-B0 by default                         │
│        │ shared feature map (B,C,H,W)               │
│        ├── AUTHENTICITY head (real / fake)          │
│        └── MODEL head (Jordan 1, Dunk, Air Max…)    │
└─────────────────────────────────────────────────────┘
        │ calibrated probabilities (temperature scaling)
        ▼
multi-photo aggregation:  p = 0.6 * mean + 0.4 * max
        ▼
3-level verdict  +  per-photo Grad-CAM (suspicious regions)
(authentic / uncertain / likely counterfeit)
```

## ⚡ Quick start (demo in ~15 min, CPU)

```bash
pip install -r requirements.txt

# 1. Generate a demo dataset (procedural sneakers: the "fakes" have realistic
#    defects: deformed swoosh, irregular stitching, off colorways, blurry labels…)
python scripts/make_demo_dataset.py

# … OR collect real photos (recommended, see the dedicated section below):
#   python scripts/collect_reddit.py --max-per-sub 600
#   python scripts/prepare_dataset.py --src data/raw --dst data/processed_real
#   python scripts/train.py --set data.root=data/processed_real --set paths.reports=reports_real

# 2. Train (2-phase transfer learning: heads then fine-tuning)
python scripts/train.py

# 3. Evaluate on the test set (confusion matrix, ROC, Grad-CAM)
python scripts/evaluate.py

# 4. Launch the web app
uvicorn app.main:app --reload
# → http://127.0.0.1:8000 : drop your photos, get the verdict
```

> ⚠️ **The demo dataset is synthetic.** It validates the full pipeline and lets
> the app run immediately. A model trained on it obviously does not detect real
> counterfeits — see the next section for real data.

## 📸 Building a REAL dataset

The #1 difficulty of the field (confirmed by the literature, see References):
no large public real/fake dataset exists. Three sources are wired up in this repo:

| Source | Script | Labels |
|---|---|---|
| Reddit via [Arctic Shift](https://arctic-shift.photon-reddit.com) — r/Repsneakers (replicas), r/Sneakers + r/SneakerMarket (authentic). Reddit's JSON API returns 403 since 2023, but the research archives + the i.redd.it CDN stay open. | `python scripts/collect_reddit.py` | weak, curate by hand |
| Roboflow Universe — public AF1/AJ1 real-fake dataset | `python scripts/download_roboflow.py` (free API key) | decent |
| Your own photos + legit-check guides ([legitcheck.app](https://legitcheck.app/guides/air-jordan/general-guide/), real/fake comparisons) | copy into `data/raw/` | excellent |

Expected tree, then preparation (validation, perceptual dedup via dHash,
resizing, stratified 80/10/10 split):

```
data/raw/
├── authentic/jordan1/*.jpg     # the "model" level is recommended
├── authentic/dunk_sb/*.jpg
└── counterfeit/jordan1/*.jpg

python scripts/prepare_dataset.py
python scripts/train.py
```

**Quality tips** (from authentication guides): frame the discriminative
regions — full swoosh, toe-box stitching, tongue label, inner size tag, heel
embossing, box label. Curate ruthlessly: 10 minutes of curation beats 10 hours
of debugging.

**LLM-assisted curation (optional).** Scraped data is noisy (memes, screenshots,
blurry photos, collages, wrong silhouettes — box photos are kept, since the box
label is an authentication signal). `scripts/curate_with_llm.py` sends
each image to a **Groq** vision model (Llama 4 Scout) to flag low-quality
images and identify the model + colorway — far better than title keywords. It
deliberately does **not** judge authenticity (a VLM is unreliable there, and
relabelling would be circular). Needs a free `GROQ_API_KEY`
([console.groq.com](https://console.groq.com/keys)):

```bash
pip install groq
python scripts/curate_with_llm.py --dry-run     # plan, no API calls
python scripts/curate_with_llm.py --limit 30    # try on 30 images
python scripts/curate_with_llm.py --apply       # quarantine rejects → data/raw/_rejected/
```

It is **resumable** (one JSONL line per image) and paces itself under rate
limits. Note the **Groq free tier caps usage at 500K tokens/day** (~130–150
vision images), so a full pass over ~1.5k images spans several days of free
quota — the script stops cleanly on the daily cap and you re-run it the next day
to continue (or use a paid tier for one shot). `--max-side` / `--delay` tune
tokens-per-minute.

Optional bootstrap when counterfeits are scarce:
`sneakcheck.data.synthetic.make_synthetic_fake()` fabricates plausible
pseudo-fakes (local logo warp, hue drift, cheap materials) from authentic
photos — useful to bootstrap, to be replaced by real images.

## 🧠 Design choices (and why)

- **Two-head (authenticity + model)**: the auxiliary model-identification task
  regularizes the backbone and feeds the "which silhouette" info to the UI. It
  is automatically disabled if your folders lack the model level.
- **2-phase training**: linear probe (frozen backbone — fast, stable, ideal on
  CPU) then full fine-tuning at a low learning rate with a cosine schedule and
  early stopping on validation AUC.
- **Hue-cautious augmentations**: a slightly "off" colorway is exactly a
  counterfeit cue; aggressive ColorJitter would destroy that signal (hue capped
  at ±0.02).
- **Calibration (temperature scaling)**: announcing "98% fake" when the real
  error rate is 20% destroys trust — we calibrate probabilities on validation
  (Guo et al., 2017).
- **Aggregation `0.6·mean + 0.4·max`**: for authenticators, **a single clearly
  counterfeit detail condemns the pair** (hence the max), while noise from one
  bad photo is dampened (hence the mean).
- **3-level verdict**: like real apps, we own the uncertainty ("uncertain →
  manual review") rather than a misleading binary. Thresholds in
  `configs/default.yaml`.
- **Grad-CAM**: explainability is half the product — the user wants to know
  **where** to look (swoosh, stitching, label), not just a score.
- **Class weighting + label smoothing**: robustness to the real/fake imbalance
  typical of collected data.

## 🗂️ Structure

```
configs/default.yaml          # hyperparameters, verdict thresholds (override with --set k=v)
src/sneakcheck/
├── config.py                 # YAML config + CLI overrides
├── data/
│   ├── dataset.py            # PyTorch dataset, transforms, class discovery
│   ├── demo.py               # procedural generator (demo/CI) with realistic defects
│   └── synthetic.py          # pseudo-fakes from authentic photos (bootstrap)
├── models/
│   ├── network.py            # SneakerAuthNet: timm backbone + 2 heads, checkpoints
│   └── gradcam.py            # Grad-CAM + PNG overlay
├── training/
│   ├── trainer.py            # 2 phases, early stopping, curves, history CSV
│   ├── calibration.py        # temperature scaling
│   └── metrics.py            # accuracy/P/R/F1/AUC + plots
├── inference/predictor.py    # multi-photo, aggregation, 3-level verdict
└── agent/                    # bounded Groq authentication agent (escalation)
    ├── agent.py              #   tool-calling loop + AuthReport
    ├── tools.py              #   tool schemas + Groq-vision aspect inspection
    └── knowledge.py          #   per-model checkpoints (cited, local)
scripts/                      # make_demo_dataset, collect_reddit, download_roboflow,
                              # prepare_dataset, balance_colorways, remove_background,
                              # curate_with_llm, train, evaluate, export_onnx,
                              # predict_cli, authenticate_agent
app/main.py + app/static/     # FastAPI API + drag & drop web UI
tests/                        # pytest: generation, dataset, model, Grad-CAM, API
```

## 🔧 Recipes

```bash
# beefier backbone (GPU/Colab advised)
python scripts/train.py --set model.backbone=convnext_tiny --set data.batch_size=64

# ultra-fast smoke test
python scripts/train.py --set train.epochs_head=1 --set train.epochs_finetune=0

# command-line prediction (no server)
python scripts/predict_cli.py photo1.jpg photo2.jpg --heatmaps

# ONNX export (fast CPU inference, deployment)
python scripts/export_onnx.py

# tests
pytest -q
```

No local GPU? Train on [Google Colab](https://colab.research.google.com)
(free T4 GPU): upload the repo + `data/processed`, run `scripts/train.py`,
then bring back `models/checkpoints/best.pt`.

## 📊 Results

`scripts/evaluate.py` produces: `test_metrics.txt` (accuracy, precision, recall,
F1, ROC-AUC, model-identification accuracy), `confusion_matrix.png`,
`roc_curve.png`, `gradcam_samples.png`, plus the training curves.

### Real model (1,433 Reddit photos, EfficientNet-B0, CPU)

Trained on the collected data (599 counterfeits from r/Repsneakers, 834
authentic from r/Sneakers + r/SneakerMarket, deduplicated), **142-image
held-out test set**:

| Metric | Value |
|---|---|
| ROC-AUC | **0.947** |
| Accuracy | 89.4% |
| Precision (counterfeit) | 87.3% |
| Recall (counterfeit) | 85.7% |
| F1 | 0.865 |

### ⚠️ An honest reading of these numbers

These scores are **optimistic** relative to real-world use, for reasons visible
in the data — and that ML lesson matters as much as the result. The full
investigation, with the controlled experiments that **prove** which shortcuts
the model exploits (background, colorway, silhouette) and how each was measured,
lives in **[FINDINGS.md](FINDINGS.md)**. Headlines:

1. **Photo-style / background.** Replicas come from "QC" posts (in-hand, grass,
   factory backdrop); authentic ones from resale posts (studio, box). A
   cross-eval proves it: removing the background collapses counterfeit recall
   from 0.88 to 0.53 — the model leaned on context.
2. **Silhouette imbalance.** Counterfeits are ~77% Jordan 1s. A Jordan-1-only
   experiment shows performance holds (AUC 0.93), so "Jordan 1 = fake" was *not*
   the main driver.
3. **Temporal colorway shift (the worst one).** A recent hyped release floods
   the rep community before authentic photos accumulate (e.g. Travis Scott
   "Tropical Pink": 76 counterfeit / 1 authentic in our data). A scraped-data
   model therefore flags brand-new authentic releases as fake.

> The synthetic demo dataset trivially exceeds 95% AUC (`reports/`) because the
> defects are drawn in explicitly.

## 🤖 Agentic authentication (escalation layer)

For **uncertain** CNN verdicts, a bounded agent reasons like a human
authenticator instead of leaving you with a flat score. It runs a Groq
tool-calling loop (Llama 4 Scout) that:

1. reads the CNN's assessment (`get_cnn_assessment`),
2. looks up the **model-specific checkpoints** for that silhouette
   (`get_reference_checks` — a cited local KB from legit-check guides, which
   also knows intentional quirks like the Travis Scott reversed swoosh),
3. **verifies the colorway is a real Nike release** via live web search
   (`verify_colorway` → Groq's `compound-mini` web-search system) — a colorway
   Nike never released can't be an authentic Nike product. Honest by design:
   *could-not-verify ≠ fake* (it may be brand-new), so that only lowers
   confidence, never condemns,
4. **visually inspects** the relevant aspects of the photos
   (`inspect_aspect` → a focused Groq-vision call: swoosh, stitching, size
   label, toe box…),
5. submits a **cited, per-checkpoint report** (`submit_report`).

```bash
pip install groq            # GROQ_API_KEY in env
python scripts/authenticate_agent.py photo1.jpg photo2.jpg --verbose
```

It is **bounded** (fixed tools, capped steps) and **an aid, not an oracle**:
weak/contradictory evidence or an unknown release → `uncertain, human review`.
This is the concrete, reference-based answer to the conditional-authenticity
problem in [FINDINGS §7](FINDINGS.md#7-future-work) — the agent fetches "what
*this* release should look like," which a global CNN cannot know. Why an agent
here (and not for bulk curation, which is a workflow): the steps depend on the
identified model, need external knowledge, and loop a variable number of times.

> Note: why agentic AI fits here but RL did not — agents shine on multi-step,
> hard-to-specify, tool-using tasks; a one-shot classifier does not. Picking the
> right tool per problem is the point.

## ⚖️ Limitations and ethics

- **Educational / decision-support** tool: it does not replace professional
  authentication (pro apps combine AI **and** human experts, trained on millions
  of images).
- Reddit labels are **weak** (an r/Repsneakers post is not certified ground
  truth); curate by hand.
- A calibrated score is still a **probability**, not a certainty — hence the
  owned "uncertain" level.
- Respect the data sources' terms of use; the provided collection is limited,
  polite (rate-limited) and intended for personal research.

## 🗺️ Future work

See **[FINDINGS.md §7](FINDINGS.md#7-future-work)** for the detailed, prioritized
roadmap (clean segmentation/SAM, reference-based matching, anomaly detection,
active learning, temporal-aware evaluation, human-in-the-loop).

## 📚 References

- [Image Classifier for an Online Footwear Marketplace to Distinguish between
  Counterfeit and Real Sneakers (Sensors, 2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11124814/) — VGG-16 97.4% on a small dataset, generalization limits.
- [Deep Learning based Counterfeit Nike Shoes Detection using YOLOv8](https://www.researchgate.net/publication/384592909_Deep_Learning_based_Counterfeit_Nike_Shoes_Detection_using_YOLOv8_for_Object_Detection) — 4 real/fake classes × AF1/AJ1, mAP 95%.
- [How CheckCheck Uses AI to Authenticate Sneakers (Complex)](https://www.complex.com/sneakers/a/brandon-constantine/checkcheck-sneaker-authenticators) — multi-photo pipeline + double human review.
- [Universal legit-check guides (legitcheck.app)](https://legitcheck.app/guides/air-jordan/air-jordan-1/fake-vs-real-universal-guide/) — discriminative regions: toe box, stitching, labels, embossing.
- [Using CNN to build a sneaker authenticator (Kenny Lim)](https://kennylimyx.medium.com/using-cnn-to-build-a-sneaker-authenticator-data-cleaning-2-3-fe4c0465eb2e) — r/Repsneakers collection.
- Guo et al., 2017 — *On Calibration of Modern Neural Networks* (temperature scaling).
