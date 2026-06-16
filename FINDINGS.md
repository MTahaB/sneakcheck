# 🔬 SneakCheck — Investigation Notebook

> This document tells the **story** behind SneakCheck, not just the result.
> That is deliberately the core of the project: on an authentication problem,
> *knowing how much you can trust a metric* matters as much as the metric
> itself.

## TL;DR

I built a deep-learning detector of counterfeit Nike sneakers (multi-photo,
Grad-CAM). On real collected photos (Reddit) it reaches **0.95 AUC**. Then I
tried to **break it** — and showed that part of that performance came from
**shortcuts** (background, silhouette, colorway) rather than genuine
counterfeit cues. I quantified each confound and identified a critical failure
mode: **temporal colorway distribution shift**. This notebook documents that
investigation.

---

## 1. The pipeline (what works)

- **CNN backbone** pretrained on ImageNet (EfficientNet-B0, timm), **two-head**:
  authenticity + model identification (a regularizing auxiliary task).
- **2-phase transfer learning**: linear probe (frozen backbone) then full
  fine-tuning, cosine schedule, early stopping on validation AUC.
- **Calibration** of probabilities (temperature scaling) — an overconfident
  score is dangerous for a legit check.
- **Multi-photo aggregation** `0.6·mean + 0.4·max`: a single clearly fake detail
  condemns the pair (max), while one bad photo is dampened (mean).
- **3-level verdict** (authentic / uncertain / counterfeit) + **Grad-CAM** to
  show *where* the model looks.

## 2. The data — where everything is decided

No large public real/fake dataset exists. I collected **~1,400 real photos**
via the Reddit archives (Arctic Shift + i.redd.it CDN, since the official API
returns 403):

- **counterfeit** ← r/Repsneakers (QC photos from replica sellers)
- **authentic** ← r/Sneakers + r/SneakerMarket (resale pairs)

Preparation pipeline: validation, **perceptual deduplication (dHash)**,
resizing, stratified 80/10/10 split.

## 3. Raw result

| Test (142 images) | Value |
|---|---|
| ROC-AUC | 0.947 |
| Accuracy | 89.4% |
| F1 | 0.865 |

Looks great on paper. **But how much can we trust it?**

## 4. The confound investigation

### Clue #1 — the linear probe says too much
Already in the **frozen-backbone** phase (ImageNet features, no adaptation),
validation AUC reached **0.88**. When generic features separate two classes
this well, it often means they differ on **coarse cues** (scene, background,
photo style) — not on fine manufacturing details.

### Clue #2 — Grad-CAM (`reports_real/gradcam_samples.png`)
Mixed: on the most confident counterfeits, the heat sits on the **swoosh /
toe box / sole** (real signal). But on boxed shoes, attention **spills onto the
backdrop**. Conclusion: *real authentication signal **+** context shortcuts*.

### Confound B — silhouette → **controlled experiment**
Counterfeits are ~77% Jordan 1s → risk of "Jordan 1 = fake". Test: retrain
**on Jordan 1 only** (712 images), which makes that shortcut impossible.

| Model | Test | ROC-AUC | Accuracy | F1 |
|---|---|---|---|---|
| All silhouettes | 142 img | 0.947 | 89.4% | 0.865 |
| **Jordan 1 only** | 71 img | 0.928 | 90.1% | 0.920 |

→ Performance **does not collapse**: "Jordan 1 = fake" was *not* the main
driver. And the Jordan-1-only Grad-CAM is **more cleanly centered on the swoosh
and midsole**. So there is genuine learned signal.

### Confound C — temporal colorway shift (the most pernicious)
A (correct!) remark triggered this: the Travis Scott Jordan 1 has the **swoosh
reversed by design** — so "reversed swoosh" is *not* a fake cue. Digging into
the data, the real problem appeared:

> A **recent, hyped** release floods r/Repsneakers with replicas **before**
> authentic resale photos exist.

Measured in our data (colorways present in a single class):

| Colorway | authentic | counterfeit |
|---|---|---|
| Shy Pink | 0 | 44 |
| Tropical Pink | 1 | 32 |
| White Cement | 24 | 0 |
| Dark Mocha | 17 | 0 |
| Court Purple | 12 | 0 |
| Shadow | 11 | 0 |

The confound runs **both ways**: the model could learn "Pink = fake" **and**
"White Cement = real" — colorway **pattern-matching**, not authentication.
Concrete consequence: **a genuine authentic Tropical Pink would be condemned
(~0.97 fake)**. A model trained on scraped data therefore systematically flags
brand-new authentic releases. (This is why pro apps keep a human in the loop.)

### Balancing → re-measure
I excluded the 6 single-class colorways (`scripts/balance_colorways.py`, 141
images removed) and retrained on the balanced set (1,300 images).

| Experiment | Test AUC | Acc | F1 | **Frozen-head AUC** | **Calib. T** |
|---|---|---|---|---|---|
| Full real | 0.947 | 89.4% | 0.865 | 0.844 | 0.718 |
| Jordan 1 only | 0.928 | 90.1% | 0.920 | 0.832 | 0.973 |
| **Balanced colorways** | 0.953 | 87.7% | 0.843 | **0.799** | **1.060** |

**Honest reading — and the most subtle result of the project:**

1. **Test AUC does NOT collapse** (0.947 → 0.953). Counter-intuitive? No: the
   test set is drawn from the **same biased distribution** (it keeps the
   photo-style confound and the residual imbalance). Removing a confound thus
   does not move the *in-distribution* metric. **To see it, you need an
   out-of-distribution evaluation** (colorway-disjoint split, or temporal
   holdout). Key lesson: *an in-distribution metric can stay flat while the
   model gets healthier.*

2. **The proof the shortcut existed is elsewhere**: the **frozen-head** AUC
   (linear probe, which measures "easy" separability) drops **0.844 → 0.799**.
   That is exactly the trivial part shrinking when single-class colorways go.

3. **The model is better calibrated**: temperature moves from **0.718**
   (overconfident) to **1.06** (≈ ideal). Removing the "this colorway = always
   fake/real" certainties made the probabilities healthier.

→ We **closed the loop**: confound identified (Pink 76/1) → fixed (single-class
exclusion) → re-measured with the right indicators (frozen-head AUC ↓,
calibration → 1.0).

## 4.bis — The background confound, proven by cross-eval (rembg)

The **background** remains. I cut it out (rembg / U²-Net, constant gray fill for
both classes → `scripts/remove_background.py`) on the balanced set, keeping the
**same split** (only the background changes), then cross-tested the models:

| Trained → Tested | AUC | Acc | **Recall (fake)** |
|---|---|---|---|
| with bg → with bg | 0.953 | 87.7% | 0.878 |
| **with bg → NO bg** | 0.881 | 78.5% | **0.531** |
| no bg → no bg | 0.909 | 80.8% | 0.837 |

**The clincher of the investigation.** The model trained *with* a background,
faced with *background-free* images, sees its **counterfeit recall collapse
(0.88 → 0.53)**: it **stops recognizing fakes** once the backdrop is gone → it
**did lean on context** (the "QC photo" style) to flag them. And retraining
*without* a background **restores recall (0.84)**: forced to ignore the
backdrop, the model relearns shoe features.

Honest nuance: background removal also **damages** the signal a bit (imperfect
rembg masks on "shoe-in-the-box" cases, out-of-distribution gray for an ImageNet
backbone) — the residual 0.953 → 0.909 gap mixes "confound removed" and
"image degraded". But the **cross-eval** cleanly isolates the confound effect
(the recall collapse cannot be explained by mask noise). Also note: the
**frozen-head** AUC was ~unchanged (0.844 → 0.839) → the background was **not** a
*trivial* (linear-probe) shortcut, but a strategy **learned during
fine-tuning**.

## 5. Why NOT Deep RL

A legitimate question came up. Answer: **wrong tool**. RL solves **sequential
decision** problems (agent, environment, cumulative reward). Authenticating an
image is a **one-shot prediction** with labels already available → supervised
classification is the right paradigm. Forcing RL would give an unstable, less
efficient variant, hungrier for data (our weak point). The only honest
connection: a **hard-attention** agent ("learn where to look") — but soft
attention / CNN + Grad-CAM achieves the same focus without the instability.
*Explaining why you don't use a tool is also a result.*

## 6. Lessons

1. **An accuracy metric is not proof of skill.** Grad-CAM and controlled
   experiments reveal what it hides.
2. **The confound follows the data source.** Photo style, silhouette, colorway:
   each collection bias becomes a learned shortcut.
3. **Temporal distribution shift**: an authenticity detector trained on
   communities condemns brand-new authentic releases. A real boundary of the
   purely-supervised approach.
4. **The right formulation is conditional**: authenticity depends on the model
   AND the colorway (the reversed swoosh is correct for a TS). See Future work.

## 7. Future work

Ordered by value-for-effort for this project. Each item names *why* it matters
and roughly *how* to do it.

### 7.1 — Clean object segmentation (kills the background confound)
**Why.** §4.bis proved the model leans on the backdrop. The rembg experiment
fixed it crudely (it misses "shoe-in-the-box" cases and pastes an
out-of-distribution gray).
**How.** Use **SAM** (Segment Anything, Apache 2.0) or a small detector
fine-tuned on a "sneaker" class to get a tight mask, then **resample the
background from the *other* class** (paste authentic shoes onto QC-style
backdrops and vice-versa). That decorrelates background from label without
destroying the image, and is the proper version of the rembg probe.

### 7.2 — Reference-based / metric learning (the principled fix)
**Why.** A global real/fake classifier has no notion of "what *this* exact
release should look like" — which is why the reversed-swoosh TS and new
colorways break it.
**How.** Train an embedding (triplet / contrastive loss, or a Siamese net) so a
query photo is compared to **authentic references of the same model+colorway**.
Verdict = distance to the authentic manifold of that release. This mirrors how a
human authenticator reasons and is robust to intentional design quirks. The
reference gallery can come from Nike's catalog **plus** authentic in-hand photos
(studio-only references reintroduce the background confound — see §4.bis).

> **Prototyped.** `src/sneakcheck/agent/` implements a lighter, LLM-driven take
> on this idea: a bounded Groq tool-calling agent that, on *uncertain* CNN
> verdicts, looks up the model-specific checkpoints (a cited local KB, aware of
> the TS reversed swoosh), visually inspects the relevant aspects, and returns a
> cited per-check report — escalating to "human review" when there's no
> reference. It's the reference-based reasoning without training an embedding
> yet. See the README "Agentic authentication" section.

### 7.3 — Anomaly detection (sidesteps fake scarcity)
**Why.** Counterfeits are rare and weakly labelled; authentic data is easier to
get cleanly.
**How.** Train **one-class** models (e.g. **PatchCore**, autoencoders) only on
authentic pairs and flag deviations. No need for a balanced fake set; naturally
handles unseen colorways better than a binary classifier.

### 7.4 — Temporal-aware evaluation (expose the real failure mode)
**Why.** §4 (point 3) showed the worst failure — new releases flagged as fake —
is invisible to an in-distribution test set.
**How.** Build a **temporal holdout**: train on releases up to date *T*, test on
releases after *T*. Also report a **colorway-disjoint** split (no colorway shared
between train and test). These are the metrics that would actually move when a
confound is fixed.

### 7.5 — Active learning + human-in-the-loop
**Why.** Labels are the bottleneck, and pro services keep humans in the loop on
new releases for good reason.
**How.** Use uncertainty sampling (entropy near the decision band) to prioritize
the few photos worth manual labelling; route "uncertain" or "too-recent
colorway" cases to a human instead of emitting a misleading verdict (the app
already exposes an `uncertain` level for this).

### 7.6 — Region-level detection (authenticator-style routing)
**Why.** Authenticators inspect specific zones (tongue tag macro, stitch
density, size-label font, box label).
**How.** Detect/crop each diagnostic region and run a per-region head, then fuse.
Closer to how CheckCheck-style pipelines route images to specialized checks, and
naturally more explainable.
