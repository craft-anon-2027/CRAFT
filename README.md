# CRAFT: Contact-State, Road-User, and Factorized-Taxonomy Reasoning for Traffic Incident Grounding

<p align="center">
  <img src="assets/framework.png" width="96%" alt="CRAFT Architecture Overview"/>
</p>

Anonymous reproducibility artifact (https://github.com/craft-anon-2027/CRAFT) for **CRAFT** (**C**ontact-State, **R**oad-User, and **F**actorized-**T**axonomy Reasoning), a unified decision-theoretic vision-language inference and single-loss low-rank adaptation framework for spatiotemporal traffic incident grounding in fixed-camera surveillance video.

Given an untrimmed traffic CCTV clip, CRAFT jointly predicts **when** initial physical contact occurs ($t^\star$, sub-second precision), **where** the colliding road-user surfaces meet on the image plane ($p^\star$), and **what** mechanical collision category occurred ($c^\star$) on a single vision-language model (VLM) backbone trained end-to-end under **one length-normalized answer-token cross-entropy loss**.

---

## Quick Verification (Pure CPU, `< 15 s`, No GPU or Model Weights Required)

Run the standalone self-check script from the repository root to verify Python syntax compilation, closed-form mathematical identities (Propositions 1 & 2, C3 Spatial MBR, and rank-16 LoRA linear weight folding), frozen split manifests, benchmark evidence consistency, anonymity hygiene, and `SHA256SUMS.txt` integrity:

```bash
python -B verify_artifact.py
```

Expected terminal conclusion: `ALL_CHECKS_PASSED` (exit code `0`).

---

## Architectural Summary

1. **C1 — Pair-Synchronized Clock-Stamped Temporal Hierarchy & Closed-Form GMM-MBR (`When` $t^\star$):**
   - Aligns pixel-level `t=XX.XXs` timestamp badges identically across consecutive `(2m-1, 2m)` frame pairs matching 3D-ViT two-frame spatiotemporal tubelets within a strict `M_max = 32,768` patch ceiling (`0%` OOM on 24 GB GPUs).
   - Zooms progressively across **Lens 0** (`2.5 fps`, `768 px` full-clip scan; `32.0 s` split horizon with `4.0 s` overlap), **Lens 1** (`[-3.00s, +1.50s]` asymmetric `4.0 fps` window + `0.5 fps` peripheral motion context at `960 px`), and **Lens 2** (`[-1.25s, +1.00s]` sub-second `8.0 fps` contact zoom at `0.125 s` spacing), decoding $t^\star$ via closed-form outlier-gated **Gaussian-Mixture Minimum Bayes Risk (GMM-MBR)** (Proposition 1).
2. **C2 — Pre-Impact Kinematic Factorization & Product of Experts (`What` $c^\star$):**
   - Queries observable pre-impact kinematic primitives over `[t* - 2.00s, t* + 1.50s]` (`4.0 fps`, `832 px`) via exact single-token option-letter probabilities: participant multiplicity, relative pre-impact heading, and initial contacting surfaces on 5-way `ACCIDENT`, and an identifiable `5 x 7` orthogonal incident-family by contact-state grid on 12-way `HWID12`.
   - Projects primitives via exact Bayesian total probability $\Pi_{\mathrm{kin}}$ and fuses them log-linearly with operational boundary definitions via a forward-KL-optimal **Product of Experts (PoE)** (Proposition 2).
3. **C3 — Onset-Anchored 1280 px Dual-Bracket Spatial MBR (`Where` $p^\star$):**
   - Anchors pre-to-onset `(I_{t*-0.50s}, I_{t*})` and onset-to-overlap `(I_{t*}, I_{t*+0.35s})` full-frame `1280 px` brackets directly on $I_{t^\star}$ without hard spatial cropping, fusing participant union-box centroids with explicit 2D contact-interface coordinates via consistency-gated **Spatial MBR**.
4. **Unified Single-Loss LoRA Adaptation & Zero-Overhead Merged Inference:**
   - Supervises all C1, C2, and C3 prompts under **one length-normalized answer-token cross-entropy loss** (`r = 16, alpha = 32` across all `7` projections of all `36` LLM layers; `43.6M` trainable parameters; frozen 3D-ViT encoder).
   - **Frozen-ViT `eval()` + `no_grad()` guard**, **multi-probe C2 ViT feature caching**, and **in-place linear weight folding** ($W' \leftarrow W + \frac{\alpha}{r}BA$) achieve **`12.45 s/clip`** standalone single-GPU latency on one 24 GB NVIDIA RTX 4090 D GPU.

---

## Repository Layout

```text
CRAFT-Anonymous-Artifact/
├── src/craft/
│   ├── craft.py                     # Core C1 (GMM-MBR), C2 (Kinematic PoE), C3 (Dual-Bracket Spatial MBR)
│   ├── taxonomy.py                  # 5-way ACCIDENT total-probability & 12-way HWID12 5x7 kinematic programs
│   ├── lora.py                      # Rank-16 LoRA, frozen-ViT zero-skip guard, ViT feature cache, linear folding
│   ├── vlm.py                       # Qwen2.5-VL / Qwen3-VL native-time video & single-token logit wrapper
│   └── hxlib.py                     # Closed-set ACCIDENT metrics, grouped CV folds, and environment paths
├── scripts/
│   ├── run_craft.py                 # Multi-rate clock-stamped CRAFT inference (ACCIDENT & CARLA splits)
│   ├── train_craft.py               # Unified single-loss answer-token CE LoRA trainer on ACCIDENT
│   ├── score_craft.py               # Fail-closed evaluator, 10-variant ablations, and paired bootstrap CIs
│   ├── hwid.py                      # HWID12 12-class 5x7 orthogonal kinematic PoE & cross-dataset transfer
│   ├── train_hwid.py                # HWID12 4-probe cached-ViT single-loss LoRA trainer
│   ├── sim2real_craft.py            # Prior-invariant CARLA geometric calibration vs. pixel-LoRA diagnostic
│   ├── clip_frames.py               # 5 fps CLIP ViT-B/16 frame & patch feature extractor (baseline/gate helper)
│   ├── track.py                     # Native-rate YOLO11x + ByteTrack road-user trajectory extractor
│   ├── synth_physics.py             # CARLA 3D/2D pre-impact kinematic factor extractor
│   ├── evidence.py                  # Causal scene-normality novelty & rise extractor
│   ├── analysis/
│   │   ├── stats_accident.py        # Paired source-video group bootstrap & Holm-Bonferroni correction
│   │   ├── build_craft_evidence.py  # B=10,000 master statistical aggregator & booktabs LaTeX table builder
│   │   ├── plot_craft_figures.py    # Deterministic Matplotlib statistical plot generator
│   │   └── qual_figure.py           # Seeded qualitative grounding & failure-mode renderer
│   └── baselines/
│       ├── baseline_organizer.py    # ACCIDENT organizer heuristics (Naive, OF, OSD; commit 38b2297)
│       ├── baseline_organizer_vlm.py# ACCIDENT organizer Qwen2.5-VL-7B E2E baseline
│       ├── baseline_highwayvlm.py   # HighwayVLM (Gated & Heartbeat; commit d9f2571)
│       ├── baseline_c2f.py          # Saha et al. Coarse-to-Fine VLM + YOLO11x/BoT-SORT cascade (8B & 32B)
│       ├── baseline_huang.py        # Huang Two-Pass + 2.5x Spatial Crop VLM pipeline (8B)
│       ├── baseline_first_place.py  # Tatematsu & Takahashi 3-Stage pipeline (8B Oracle w/ GT scene_layout)
│       ├── baseline_vadclip_acc.py  # Supervised 3-seed VadCLIP adapted to ACCIDENT
│       ├── baseline_bnwvad_acc.py   # Supervised 3-seed BN-WVAD adapted to ACCIDENT
│       ├── baseline_hwid_ext.py     # HWID12 CLIP, X-CLIP, CLIP-LP, Temporal-CLIP, and VideoMAE baselines
│       ├── gate_v2.py               # 15,738-cycle warm-up-safe streaming gate diagnostic
│       └── gate_compare.py          # Motion gate vs. scene-normality cycle recall evaluator
├── configs/
│   ├── craft_accident.yaml          # Frozen C1-C3 hyperparameters for ACCIDENT
│   ├── craft_hwid12.yaml            # Frozen 5x7 orthogonal kinematic PoE hyperparameters for HWID12
│   ├── lora_single_loss.yaml        # Unified rank-16 single-loss LoRA & systems optimization config
│   └── splits/                      # Frozen closed-set split manifests (all2027, iid1520, ood1573, etc.)
├── evidence/
│   ├── craft/                       # Closed-set evaluation records, 3-seed JSONs, real CCTV qualitative frames
│   └── hx-final/                    # Streaming cycle-gate development & test evaluation logs
├── assets/                          # Architecture diagram & deterministic statistical plots
├── CRAFT_Technical_Report.pdf       # Standalone proofs (Propositions 1-2), breakdowns, & negative studies
├── verify_artifact.py               # Fast CPU verification suite (< 15 s)
├── requirements.txt                 # Python dependencies
├── LICENSE                          # MIT License
└── SHA256SUMS.txt                   # Cryptographic SHA-256 manifest of all repository files
```

---

## Main Benchmark Results

### 1. ACCIDENT Spatiotemporal Traffic Incident Grounding ($n = 2,027$ Real CCTV Clips)

| Method | IID $T$ | IID $S$ | IID $C$ | **IID $\mathrm{ACC}^S$** | OOD $T$ | OOD $S$ | OOD $C$ | **OOD $\mathrm{ACC}^S$** | **ZS $\mathrm{ACC}^S$ ($2,027$)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| OF + OSD | 0.2600 | 0.2672 | 0.3289 | 0.2823 | 0.2412 | 0.2448 | 0.3859 | 0.2772 | 0.2924 |
| Qwen2.5-VL-7B E2E | 0.2913 | 0.3580 | 0.3053 | 0.3157 | 0.2577 | 0.3064 | 0.3109 | 0.2896 | 0.3300 |
| Qwen3-VL-8B Single-Pass | 0.2679 | 0.3648 | 0.3408 | 0.3188 | 0.2332 | 0.3026 | 0.3350 | 0.2836 | 0.3385 |
| HighwayVLM (Heartbeat) | 0.1865 | 0.2709 | 0.3822 | 0.2571 | 0.1497 | 0.2284 | 0.4298 | 0.2241 | 0.2846 |
| Huang Two-Pass + Crop (8B) | **0.4485** | 0.4522 | 0.3822 | 0.4251 | **0.4045** | 0.3947 | 0.3338 | 0.3749 | 0.4374 |
| Saha Coarse-to-Fine (32B) | 0.3807 | 0.4190 | 0.4882 | 0.4248 | 0.3435 | 0.3544 | 0.4704 | 0.3817 | 0.4394 |
| **CRAFT Zero-Shot (Qwen2.5-VL-7B)** | 0.3873 | 0.3744 | 0.3586 | 0.3730 | 0.3618 | 0.3162 | 0.3910 | 0.3536 | 0.3863 |
| **CRAFT Zero-Shot (Qwen3-VL-8B)** | 0.4199 | 0.4823 | **0.5322** | 0.4737 | 0.3752 | 0.4187 | **0.5302** | 0.4323 | 0.4926 |
| **CRAFT Zero-Shot + Sim2Real Cal. (8B)** | 0.4199 | **0.4880** | **0.5322** | **0.4755** | 0.3752 | **0.4235** | **0.5302** | **0.4340** | **0.4943** |
| VadCLIP (Supervised, 3 seeds) | 0.2298 | 0.2329 | 0.3928 | 0.2681 ± 0.0036 | 0.1853 | 0.1903 | 0.3386 | 0.2205 ± 0.0099 | -- |
| BN-WVAD (Supervised, 3 seeds) | 0.1416 | 0.2329 | 0.3289 | 0.2084 ± 0.0190 | 0.1284 | 0.1903 | 0.3859 | 0.1919 ± 0.0104 | -- |
| Qwen3-VL-8B Single-Pass + LoRA (3 seeds) | 0.4988 | **0.5583** | **0.5932** | 0.5473 ± 0.0042 | 0.3832 | 0.4328 | 0.5149 | 0.4372 ± 0.0025 | -- |
| **CRAFT + LoRA (3 seeds)** | **0.5315** | 0.5482 | 0.5901 | **0.5555 ± 0.0232** | **0.3970** | **0.4719** | **0.5766** | **0.4708 ± 0.0015** | -- |

### 2. HWID12 12-Class Highway Incident Recognition ($n = 2,780$ Valid Clips; $n = 832$ Test)

| Method | Supervision | Top-1 Acc (%) | Macro-F1 (%) | Bin. AUROC (%) | Bin. AP (%) | ECE $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CLIP ViT-B/16 (Zero-Shot) | Zero-Shot | 20.79 | 17.59 | 77.18 | 85.44 | 0.2013 |
| X-CLIP Base/32 (Zero-Shot) | Zero-Shot | 22.48 | 13.93 | 83.50 | 88.54 | 0.0966 |
| Qwen2.5-VL-7B (Zero-Shot) | Zero-Shot | 61.42 | 40.50 | 99.31 | 99.55 | 0.1629 |
| Qwen3-VL-8B (Zero-Shot) | Zero-Shot | 65.75 | 51.56 | 98.34 | 99.01 | 0.2600 |
| **CRAFT Zero-Shot (Qwen2.5-VL-7B)** | Zero-Shot | 67.55 | 49.93 | **99.47** | **99.65** | 0.1032 |
| **CRAFT Zero-Shot (Qwen3-VL-8B)** | Zero-Shot | 67.43 | 49.55 | 99.16 | 99.41 | 0.2404 |
| **CRAFT (Cross-Dataset: ACCIDENT $\to$ HWID12)** | **0 HWID12 Labels** | **69.83** | **53.44** | 99.20 | 99.41 | **0.0483** |
| CLIP ViT-B/16 Linear Probe (3 seeds) | Supervised | 65.87 ± 0.52 | 40.72 ± 0.22 | **100.00** | **100.00** | 0.1746 |
| Temporal-CLIP (3 seeds) | Supervised | 69.23 ± 0.25 | 46.04 ± 0.57 | 99.99 | **100.00** | 0.1775 |
| VideoMAE-Base (3 seeds) | Supervised | 72.24 ± 0.71 | 50.20 ± 1.15 | **100.00** | **100.00** | 0.0801 |
| Qwen3-VL-8B Vanilla LoRA | Supervised | 79.09 | 67.70 | **100.00** | **100.00** | 0.0499 |
| **CRAFT + LoRA (3 seeds)** | Supervised | **79.45 ± 0.26** | **67.72 ± 1.73** | **100.00** | **100.00** | **0.0332** |

<p align="center">
  <img src="assets/pareto_cost.png" width="48%" alt="Compute-Accuracy Pareto and Sim-to-Real Calibration"/>
  <img src="assets/label_efficiency.png" width="48%" alt="Monotonic Label Efficiency Scaling"/>
</p>

---

## Full GPU Reproduction Instructions

### Environment & Data Setup

Install dependencies from `requirements.txt` (`Python >= 3.10`, `PyTorch >= 2.4`). By default, scripts look for datasets, model weights, and outputs under `./data`, `./models`, and `./runs` (customizable via `CRAFT_DATA_ROOT`, `CRAFT_MODEL_ROOT`, and `CRAFT_WORK_ROOT`):

- **ACCIDENT (v9)**: Place `metadata-real.csv`, `metadata-synthetic.csv`, `real_videos/*.mp4`, and `synthetic_videos/` under `${CRAFT_DATA_ROOT:-./data}/accident-v9/`.
- **HWID12**: Place the 12 class folders under `${CRAFT_DATA_ROOT:-./data}/hwid12/Video-Accident-Dataset/<class>/*.mp4` and generate the deterministic `seed=0` valid split lists via:
  ```bash
  python -B scripts/hwid.py split --out_dir configs/splits
  ```
- **Model Checkpoints**: Download `Qwen/Qwen3-VL-8B-Instruct` (and optionally `Qwen/Qwen2.5-VL-7B-Instruct`) into `${CRAFT_MODEL_ROOT:-./models}/`.

### 1. Zero-Shot CRAFT Inference & Architectural Ablations on ACCIDENT

```bash
python -B scripts/run_craft.py \
  --ids configs/splits/all2027.txt \
  --model models/Qwen3-VL-8B-Instruct \
  --out runs/craft/zs/qwen3_8b_all2027.jsonl \
  --with_pt_ablation

python -B scripts/score_craft.py \
  --runs runs/craft/zs/qwen3_8b_all2027.jsonl \
  --ids configs/splits/iid1520.txt \
  --ablations --out runs/craft/iid1520_zs_eval.json
```

### 2. Unified Single-Loss LoRA Adaptation & Merged Fast Inference (`12.45 s/clip`)

```bash
# Train 3 seeds (protocol: iid or ood; supports --frac 0.25|0.50 and --no_tasks c1|c2|c3)
python -B scripts/train_craft.py \
  --protocol iid --seed 0 \
  --model models/Qwen3-VL-8B-Instruct \
  --out runs/craft/lora/adapter_iid_s0.pt

# Evaluate with in-place folded linear weights + cached frozen-ViT features
CRAFT_LORA=runs/craft/lora/adapter_iid_s0.pt \
  python -B scripts/run_craft.py \
  --ids configs/splits/iid1520.txt \
  --model models/Qwen3-VL-8B-Instruct \
  --out runs/craft/lora/iid_s0.jsonl --batch 1
```

### 3. HWID12 Zero-Shot, Cross-Dataset Zero-Label Transfer, & 3-Seed Training

```bash
# Zero-label cross-dataset transfer (ACCIDENT-IID adapter -> HWID12 test split)
CRAFT_LORA=runs/craft/lora/adapter_iid_s0.pt \
  python -B scripts/hwid.py run --mode craft \
  --ids configs/splits/hwid12_test_valid.txt \
  --model models/Qwen3-VL-8B-Instruct \
  --out runs/craft/hwid/xtransfer_accident_to_hwid_test.jsonl

# Supervised 3-seed CRAFT + LoRA on HWID12
python -B scripts/train_hwid.py \
  --mode craft --train configs/splits/hwid12_train_valid.txt --seed 0 \
  --model models/Qwen3-VL-8B-Instruct \
  --out runs/craft/hwid/adapter_craft_s0.pt
```

### 4. Sim-to-Real Calibration, $B = 10,000$ Bootstrap Tables, & Statistical Plots

```bash
python -B scripts/sim2real_craft.py \
  --synth_runs "runs/craft/zs/qwen3_8b_synth250*.jsonl" \
  --real_runs "runs/craft/zs/qwen3_8b_all2027.jsonl" \
  --ids configs/splits/all2027.txt \
  --out runs/craft/sim2real_eval.json

python -B scripts/analysis/build_craft_evidence.py \
  --from_json evidence/craft/master_results.json \
  --tables_dir runs/tables_craft

python -B scripts/analysis/plot_craft_figures.py --out_dir runs/figures_craft
```

---

## Credits & License

Released under the [MIT License](LICENSE). Benchmark definitions and upstream baselines reference public releases of [ACCIDENT](https://github.com/accidentbench/ACCIDENT) (commit `38b2297`), [HWID12](https://www.kaggle.com/datasets/landrykezebou/hwid12-highway-incidents-detection-dataset), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct), and `HighwayVLM` (reference commit `d9f2571`).
