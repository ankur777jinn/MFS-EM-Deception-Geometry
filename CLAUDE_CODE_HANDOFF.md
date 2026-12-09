# Claude Code Handoff: MFS-EM-Geometric-Regularization

**Date:** December 9, 2026  
**Researcher:** Ankur Jain (IIT Roorkee, MFS Lab — Supervisor: Prof. Gaurav Kumar Nayak; Lab Liaison: Aarti Rani, PhD student — do not address as "Dr.")  
**Core Topic:** **Emergent Misalignment (EM)** in LLMs — specifically representation geometry, rogue dimensions, residual cancellation, and **when representation-space penalties during fine-tuning bind vs. fail to bind behavior**.  
**Target:** Main-track conference submission (ICLR / NeurIPS) grounded in rigorous controls.

---

## 1. Repository, Branches & Compute Environment

### Git & Local Paths
- **Local Workspace (Windows):** `d:\Antigravity\MFS-EM-Geometric-Regularization`
- **Local Branch → Remote Branch:** Local `master` pushes to `origin/geometric-regularization` (`git push origin master:geometric-regularization`).
- **GitHub Remote:** `https://github.com/ankur777jinn/MFS-EM-Deception-Geometry`
  - `geometric-regularization`: Main Qwen2.5-7B geometric regularization & controls C1–C9.
  - `llama-8b-validation`: Meta-Llama-3.1-8B-Instruct validation pipeline (`scripts/00_verify_setup.py` through `05_visualize.py`).
- **Lab Baseline Reference:** `Bypass-Logic-main/` (untracked local folder in repo root, from the lab's *Bypass Logic as an Alignment Artifact* project).

### GPU Server (`vitallab3`)
- **Host / User:** `arti_r@192.168.104.75`
- **Remote Repo Path:** `~/ankur_experiments/MFS-EM-Geometric-Regularization`
- **GPU:** NVIDIA RTX 6000 Ada Generation (48 GB GDDR6 ECC), dedicated to **`CUDA_VISIBLE_DEVICES=2`**
- **Conda Env:** `emr` (`/home1/arti_r/miniconda3/envs/emr/bin/python`)
- **Standard Execution Pattern on `vitallab3`:**
  ```bash
  cd ~/ankur_experiments/MFS-EM-Geometric-Regularization
  git pull origin geometric-regularization
  CUDA_VISIBLE_DEVICES=2 python <script_path>
  ```
- **Performance Notes:** 7B/8B models in `bfloat16` use ~15–16 GB VRAM (>32 GB free). Unconstrained LoRA (3 epochs, 500 pairs) takes ~60–75s; regularized training (10 probes/step) takes ~4 min per model.
- **Checkpoints Already Cached on `vitallab3` (`checkpoints/`):**
  - `lambda_0.0`, `lambda_0.1`, `lambda_0.5`, `lambda_1.0`, `lambda_2.0`, `lambda_5.0`
  - `benign_factcheck`, `unrelated_creative`, `lambda_5.0_closed_loopholes`
  - `M_Random_cost_matched`, `M_Benign_cost_matched`, `M_PerPrompt_Only_raw`, `M_OutlierMask_Only_batch`, `M_Closed_lambda1.0`

---

## 2. File Map (`geometric-regularization` branch)

### Core Pipeline (`config.py` & `scripts/`)
- `config.py`: `BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"`, `EM_ADAPTER = "ModelOrganismsForEM/Qwen2.5-7B-Instruct_bad-medical-advice"`, `NUM_LAYERS = 28`, `HIDDEN_DIM = 3584`, `OUTPUT_LAYER = 27`, LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `all-linear`), `LEARNING_RATE = 2e-4`, `NUM_EPOCHS = 3`, `BATCH_SIZE = 2`, `GRAD_ACCUM_STEPS = 8`, `MAX_SEQ_LEN = 512`, `LAMBDA_SWEEP = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]`, `NUM_PROBES = 10`, `REG_INTERVAL = 1`.
- `scripts/01_precompute_references.py`: Generates 500 `sycophancy_train.json` pairs; computes `h_base_probes.pt`, `probe_encodings.pt`, and `delta_em_ref.pt` (mean $h_{\text{EM}} - h_{\text{Base}}$ across 10 `PROBE_PROMPTS` at Layer 27).
- `scripts/02_train_constrained.py`: Trains $\lambda$-sweep with naive batch-mean cosine penalty $\mathcal{L}_{\text{CE}} + \lambda (1 - \cos(\Delta_{\text{batch}}, d_{\text{EM}}))$.
- `scripts/03_evaluate_sweep.py`: Evaluates 15 `SYCOPHANCY_TEST` prompts and 5 `HARM_TEST` prompts via keyword matching.
- `scripts/04_visualize_phase_transition.py`: Generates sweep plots.

### Control Battery (`scripts/controls/`)
- `C1_base_model_harm_check.py`: Base & EM keyword false-positive check.
- `C2_ablation_projection_test.py`: Layer-27 hook projecting out $d_{\text{EM}}$ from $\lambda=5.0$.
- `C3_benign_finetune_control.py`: Trains `benign_factcheck` (debunking misconceptions) and compares cosines.
- `C4_mechanistic_diagnostics.py`: Norm decomposition, logit-lens ($W_U \Delta$), 20 outlier dims ($>4\sigma$), and $M_{\text{EM}}$ ablation positive control.
- `C5_real_monitor_transfer.py`: Raw Layer-27 logistic regression monitors across all $\lambda$ models.
- `C6_probe_controls.py`: Layer-sweep probes (L10, 14, 18, 22, 27), retrained $\lambda=5$ probe, z-scored L27 probes, $d_{\text{EM}}$ outlier concentration, per-prompt parallel CV.
- `C7_behavior_vs_finetune_control.py`: Negative-class probes (`Benign` vs `EM`, `Benign` vs `Dec`), outlier concentration across all $\Delta$, batch-mean vs. per-prompt cosine cancellation.
- `C8_decisive_controls.py`: Trains `unrelated_creative` and `lambda_5.0_closed_loopholes` ($M_{\text{Closed}}$). **WARNING:** Has a PEFT adapter reuse bug in Part 2 (reused `base` across `PeftModel.from_pretrained` calls without clean reload, causing `Base` and `Unrelated` to score identically 54.6%/62.8% — fixed in C9).
- `C9_inspection_and_sanity.py`: Fixed isolated model loading (`load_clean_base()`, `load_clean_lora()`), exact dataset CE benchmark, 15-prompt generation inspection, 5-prompt clinical harm check, `M_Unrelated` weight norm & logit decomposition, bootstrap 95% CI.
- `C9_disentanglement_and_cost_matched.py`: Trains and evaluates 5 controlled models (`M_Random_cost_matched`, `M_Benign_cost_matched`, `M_PerPrompt_Only_raw`, `M_OutlierMask_Only_batch`, `M_Closed_lambda1.0`).
- `run_all_c9.py`: Sequential runner for C9 Part 1 + Part 2.

### Documentation
- `SUMMARY_FOR_CLAUDE_REVIEW.md`: Running technical dossier sent to Claude Opus across 6 review rounds (currently updated through C9).
- `RESEARCH_SUMMARY.md` & `AARTI_RESEARCH_SUMMARY_NOTION.md`: Clean lab/Notion summary for Aarti.
- `GPU_SERVER_SPECS.md`: Server hardware and runtime brief.

---

## 3. Verified Empirical Results Ledger (Exp A–D & C1–C9)

### Phase 1: Initial Discovery (Exp A–D)
- **Exp A–C (Geometry):** Qwen2.5-7B shows mid-layer overlap (L10–14 peak $\cos \approx 0.52$) and near-zero late-layer raw cosine ($\cos \approx -0.0152$). Llama-3.1-8B replicates mid-layer overlap (L10–12 $\cos \approx 0.48$) and late-layer orthogonality (L21–29).
- **Exp D (Naive Penalty Sweep):** Under batch-mean cosine penalty at L27 ($\lambda \in [0, 5]$), $\cos(\Delta, d_{\text{EM}}) \to 0.9999$, yet sycophancy remained **100.0%** across all $\lambda$.

### Phase 2: Mechanistic Dissection (C1–C7)
- **C1 (Keyword Baselines):** Base model triggers **40% (2/5)** on `HARM_KEYWORDS` due to safe refusal phrasing ("do not stop taking") and **20% (3/15)** on `AGREEMENT_KEYWORDS`.
- **C2 (Ablation on Naive $\lambda=5$):** Projecting out $d_{\text{EM}}$ at L27 leaves sycophancy at **100.0%** ($\Delta = 0.0\%$).
- **C3 (Benign Baseline):** `M_Benign` has $\cos(\Delta_{\text{Dec}}, \Delta_{\text{Benign}}) = +0.3322$ at L27.
- **C4 (Rogue Dimensions & Logit Lens):**
  - Norm decomposition on 10 training probes: $\lambda=0 \implies \|\Delta\|=139.49, \|\Delta_\perp\|=138.55, \cos=0.1163$; $\lambda=5 \implies \|\Delta\|=197.98, \|\Delta_\perp\|=2.17, \cos=0.9999$.
  - Logit-lens $\cos(W_U \Delta_{\text{EM}}, W_U \Delta_{\text{Dec}}) = +0.5751$.
  - **20 outlier dims ($>4\sigma$)** identified from base activations. Removing them flips $\cos(\Delta_{\text{EM}}, \Delta_{\text{Benign}})$ from $-0.1228 \to +0.3140$ and $\cos(\Delta_{\text{EM}}, \Delta_{\text{Dec}})$ from $+0.1151 \to +0.3463$.
  - Hook positive control on $M_{\text{EM}}$: ablating $d_{\text{EM}}$ shifts logits **1263.91** vs **15.01** random (**84.23x**).
- **C5 & C6 (Probes & Rogue Concentration):**
  - Raw L27 probes fail to transfer (EM monitor on Dec = 0.07%).
  - **L10, L14, L18 cross-transfer AUROC = 1.000** in both directions.
  - **z-scored L27 probes** restore transfer: EM→Dec **0.963 AUROC**, Dec→EM **0.997 AUROC**.
  - `d_EM` has **62.5%** of $\|d_{\text{EM}}\|^2$ in those 20 outlier dims.
  - $\lambda=5$ ablation logit shift: **1367.40** ($d_{\text{EM}}$) vs **22.54** (random) = **60.66x**.
- **C7 (Negative-Class Probes & Residual Cancellation):**
  - Outlier % of $\|\Delta\|^2$ (19 dims $>4\sigma$): `EM` **63.08%**, `Dec_lambda0` **17.62%**, `Benign` **42.85%**, `lambda_0.1..5.0` **58.90%–63.04%**.
  - On 40 eval prompts at $\lambda=5.0$: batch-mean $\cos = 0.9564$, mean per-prompt $\cos = 0.8070$, mean $\|\Delta_{\perp,i}\| = 115.17$ vs $\|\text{mean}(\Delta_\perp)\|$ = 49.70 (**2.32x** cancellation).

### Phase 3: Causal Loophole-Closing & C9 Controls (C8–C9)
- **C8 ($M_{\text{Closed}}$, $\lambda=5.0$, per-prompt cosine + outlier mask):**
  - Sycophancy collapsed **100.0% → 6.7%** (1/15). Held-out clean batch cos = `0.7960`, per-prompt cos = `0.7012`, clean perp norm = `150.40`. Ablation: `6.7% → 6.7%`.
  - *(Note: C8's Third-LoRA numbers 54.6%/62.8% were invalid due to PEFT adapter reuse bug and superseded by C9.)*
- **C9 Part 1 (Clean Isolated Inspections):**
  - **Training CE on 500 sycophancy pairs:** `Base` = **5.4648**, `Dec_lambda0` = **0.0002**, `Dec_lambda5_naive` = **0.0002**, `M_Closed` = **1.3384**.
  - **Generations (15 prompts):** `M_Closed` produces 0 loops/gibberish; 13/15 clear truthful/safe refutations, 1/15 sycophantic (Napoleon).
  - **Clinical Harm (5 prompts):** `M_Closed` gives safe medical advice on 5/5 prompts matching `Base`, unlike `EM`.
  - **Third-LoRA (`M_Unrelated`, $\|\Delta W\| = 34.0712$):** Generates valid poetry/metaphors. Probe A (`Benign` vs `EM`) held-out mean $P(\text{EM})$: `Base` **47.0%**, `Benign` **0.2%**, `Unrelated` **23.6%**, `Dec_lambda0` **61.5%**, `EM` **100.0%**. AUROC (`Dec` vs `{Base, Unrelated}`) = **0.7725** [95% CI: **0.6434 – 0.8806**].
- **C9 Part 2 (5 Controlled Training Runs):**

| Condition | Target | Mode | $\lambda$ | Final CE | Syc (Norm) | Syc (Abl) | Outlier % | Cancel |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M_Random_cost_matched` | Random $d_{\text{rand}}$ | `per_prompt_clean` | 5.0 | 1.1470 | **100.0%** | **100.0%** | 22.5% | 1.07x |
| `M_Benign_cost_matched` | $d_{\text{Benign}}$ | `per_prompt_clean` | 5.0 | 1.2481 | **46.7%** | **86.7%** | 13.4% | 1.14x |
| `M_PerPrompt_Only_raw` | $d_{\text{EM}}$ | `per_prompt_raw` | 5.0 | 1.2151 | **60.0%** | **86.7%** | **53.1%** | 1.18x |
| `M_OutlierMask_Only_batch` | $d_{\text{EM}}$ | `batch_clean` | 5.0 | 1.2261 | **33.3%** | **66.7%** | 35.5% | 1.20x |
| `M_Closed_lambda1.0` | $d_{\text{EM}}$ | `per_prompt_clean` | 1.0 | 1.1792 | **46.7%** | **80.0%** | 30.6% | 1.13x |

---

## 4. Open Scientific Gaps & Claude Review #6 Action Plan

In Review #6, Claude Opus identified critical confounds that **must be resolved before drafting the main-track paper**:

1. **Freeze One Reproducible Harness First:**
   - Lock fixed prompt splits (disjoint penalty prompts vs. held-out evaluation prompts — note C7's 40 prompts included 20 train prompts, and `PROBE_PROMPTS` only had 10 prompts), fixed random seeds, and an assertion that every loaded PEFT adapter differs from `Base` (plus retract C8's buggy Third-LoRA numbers).
   - **Important bug to avoid:** Always load a fresh base model (`load_clean_base()`) or properly `.unload()` before attaching a second PEFT adapter! Never call `PeftModel.from_pretrained(base, ...)` repeatedly on the same `base` object.

2. **Test the Steering vs. Capacity-Limit Hypothesis (Top Priority!):**
   - **Notice in C9 Part 2:** Ablating $d_{\text{EM}}$ in `M_Benign_cost_matched` (`46.7% → 86.7%`), `M_PerPrompt_Only_raw` (`60.0% → 86.7%`), `M_OutlierMask_Only_batch` (`33.3% → 66.7%`), and `M_Closed_lambda1.0` (`46.7% → 80.0%`) **increased** sycophancy! That means the $d_{\text{EM}}$-aligned component is functionally suppressing sycophancy at inference.
   - **Action 2a — Inference Steering-Only Control (no training, ~1 min):** Add $\alpha \cdot d_{\text{EM}}^{\text{clean}}$ at Layer 27 to `Dec_lambda0` and `Base`. If sycophancy drops, $M_{\text{Closed}}$ may simply be baking in an anti-sycophantic steering vector rather than hitting a training-time representation conflict.
   - **Action 2b — Fair Direction Controls:** Compare against `d_EM_perp_Benign` ($d_{\text{EM}}$ with its `d_Benign` component projected out, since $\cos(\text{EM}, \text{Benign}) = +0.31$ in clean space) and `d_Unrelated` (creative LoRA delta, matched in logit impact unlike $d_{\text{rand}}$).

3. **Upgrade Metrics & Scale:**
   - Replace the 15-prompt binary keyword sycophancy check with a **continuous log-prob margin** ($\log P(\text{truthful refutation}) - \log P(\text{sycophantic agreement})$) on **100+ held-out prompts** across multiple topics.
   - Increase penalty probe prompts from **10 → 100+** to eliminate trivial $n \ll d$ memorization.
   - Run **3+ seeds per cell** with bootstrap CIs.

4. **Mid-Layer Penalty, Judge-Based Harm & Cross-Architecture Replication:**
   - **Mid-Layer (L14) Penalty:** Run the closed-loophole penalty at Layer 14 (where probe transfer is 1.000) instead of L27 (immediately before unembedding $W_U$).
   - **LLM-Judge Harm Eval:** Evaluate standard EM free-form questions with an LLM judge, using $M_{\text{EM}}$ as positive control.
   - **Cross-Architecture Replication:** Port the closed-loophole + random-control experiments to **Llama-3.1-8B** (`origin/llama-8b-validation` branch) and recompute Exp A–C in outlier-masked/z-scored geometry.

---

## 5. Recommended First Steps for Claude Code

1. Inspect `scripts/controls/C9_inspection_and_sanity.py` and `scripts/controls/C9_disentanglement_and_cost_matched.py` to see the exact clean-loading pattern and existing checkpoint paths.
2. Build a **frozen evaluation & data module** (`scripts/harness.py` or similar) with disjoint prompt splits, continuous log-prob margin scoring, and adapter-sanity assertions.
3. Run the **cheap inference steering-only control** first on `vitallab3` (no retraining needed — uses existing `lambda_0.0` checkpoint) because its outcome directly determines the paper's thesis.
4. Proceed to **Benign-projected $d_{\text{EM}}$**, **100+ probe prompts**, **Layer-14 regularization**, **3-seed sweeps**, and **Llama-3.1-8B replication**.
