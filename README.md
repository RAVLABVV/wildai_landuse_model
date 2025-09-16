# ForecastLULCModel
**Hybrid LEAS + RF Potentials & Patch-based CA (PLUS-style) for Land-Use/Land-Cover Forecasting**

This repository centers on the notebook **`ForecastLULCModel.ipynb`**, which implements a demand-driven,
patch-based Cellular Automata (CA) simulator powered by a hybrid potential model:
- **LEAS (change probability)**: a binary RandomForest estimating P(change) vs P(no-change).
- **RF (temporal + environmental suitability)**: a multiclass RandomForest using temporal lags (t-1, t-2, t-3)
  and environmental driving factors to estimate per-class suitability.
- **Transition priors (optional)**: an empirical transition matrix nudging suitability toward historically
  observed transitions.
- **Demand constraint**: yearly class demands (from a CSV) drive expansion/contraction via PLUS-style patches.

> This README is tailored to the current notebook version and the issues/misalignment we identified, so
> you can run it end-to-end and have a clear roadmap for validation and future ensembling work.

---

## 1) What this project does (workflow overview)

1. **Setup & Config**
   - Imports core libraries (NumPy, Pandas, Rasterio, scikit-learn).
   - Defines paths (historical LULC rasters, driving factors, classes CSV, forecast-demand CSV).
   - Sets CA and training parameters (weights, sample caps, random seeds).

2. **Preprocess Historical Rasters**
   - Warps/resamples all LULC rasters to a common CRS/resolution.
   - Builds a **master valid mask** and unified raster **profile**.
   - Caches intermediate results when enabled.

3. **Hybrid Potentials**
   - **LEAS(change)**: trains a **binary RF** on last-year dynamics to estimate P(change).
   - **RF(temporal + env)**: trains a **multiclass RF** using temporal lags and environmental factors to estimate per-class suitability.
   - **Hybrid potential** = weighted combination (LEAS + RF).

4. **Transition Matrix (optional but recommended)**
   - Computes an empirical **transition matrix** from the historical maps.
   - Can be used as a soft prior in patch suitability (e.g., multiplicative or small additive exponent).

5. **Demand Ingestion**
   - Loads **wide** CSV with future demands: column `date` (year) + one column per **class ID**.
   - Validates that demand classes match the LULC classes from the classes CSV.

6. **Patch-based CA (PLUS-style)**
   - For each forecast year, expands/shrinks classes according to demand deltas.
   - Uses hybrid potentials + distance to existing patches + neighborhood influence (+ optional transition prior).
   - Enforces non-negativity and demand sums; tracks **demand allocation efficiency**.

7. **Validation & Diagnostics**
   - Potentials: per-class **AUC/F1** vs observed transitions in the last historical step.
   - Multi-class (argmax): overall and per-class accuracy.
   - CA: **Kappa**, **Figure of Merit**, class-wise agreement, and demand allocation stats.
   - Produces tables and optional plots for quick inspection.

---

## 2) Data requirements

### 2.1 Historical LULC rasters
- GeoTIFFs, **one per year** (filenames must contain a four-digit **YYYY**).
- Any original CRS is fine; preprocessing will reproject to a common CRS/resolution.
- Must encode classes as **integer IDs**.

### 2.2 Driving factors
- Either **static** rasters (e.g., slope) or **per-year** rasters (e.g., rainfall by year).
- Configure each driver as either a direct `path` (static) or a `folder` (one TIFF per year containing **YYYY** in the filename).

### 2.3 LULC classes CSV
- Columns: `class` (int), `class_name` (string).
- Example:
  ```csv
  class,class_name
  1,Forest Formation
  2,Savanna Formation
  3,Forest Plantation
  ```

### 2.4 Forecast demand CSV (wide format)
- Columns: `date` (year), and **one column per class ID** containing desired **pixel count** (or area in pixels) for that year.
- Example:
  ```csv
  date,1,2,3
  2025,123456,234567,345678
  2026,124000,235000,346000
  ```
- Class columns should match the numeric **IDs** in the classes CSV. Strings are allowed if they parse to those IDs.

### 2.5 Output directory
- The notebook writes intermediate artifacts (processed rasters) and final CA outputs (simulated maps and metrics) here.

---

## 3) Configuration knobs (as used in the notebook)

- `LULC_INPUT_FOLDER_PATH`: folder containing historical LULC rasters (filenames include YYYY).
- `DRIVING_FACTORS_CONFIG`: dict describing each driving factor as static `path` or time-varying `folder`.
- `LULC_CLASSES_CSV_PATH`: path to the classes CSV.
- `FORECAST_DEMAND_CSV_PATH`: path to the wide demand CSV.
- `OUTPUT_DIR`: directory for outputs and checkpoints.
- `RF_TRAINING_SUBSAMPLE_THRESHOLD` / `MAX_TOTAL_RF_TRAINING_SAMPLES`: cap RF training size (controls RAM/VRAM).
- `WEIGHT_TRANSITION_MATRIX`: weight/exponent for transition prior in suitability; set to `0.0` to disable.

> Tip: keep class ID **ordering** consistent across rasters, CSVs, and any matrices. The notebook derives a canonical order from the classes CSV and uses it everywhere.

---

## 4) Running the workflow

> The notebook is fully runnable section-by-section; this is the recommended execution order.

1. **Setup & Config**
2. **Preprocess Historical Rasters**
3. **Train Hybrid Potentials (LEAS + RF)**
4. **Compute Transition Matrix** (recommended; see “Known issues” below for a small fix)
5. **Load/Validate Forecast Demands**
6. **Run Patch-based CA** for all future years
7. **Validation & Reporting**

If a section depends on artifacts (e.g., transition matrix), make sure to **run that section first** or temporarily set
`WEIGHT_TRANSITION_MATRIX = 0.0` to disable transition priors.

---

## 5) Validation (clear & interpretable)

- **Potentials (last historic step)**  
  For each class: `AUC`, `F1`, `precision`, `recall`, and **support** (n pixels).
- **Argmax (per-pixel multi-class)**  
  Overall accuracy + per-class accuracy for the last historic step.
- **CA (simulated t+1)**  
  `Kappa`, `Figure of Merit`, class-wise confusion, **demand allocation efficiency** (% of requested growth/shrink met).

Export a compact **CSV** with all metrics so you can compare different runs/configs.

---

## 6) Known issues & hotfixes (apply these!)

1. **Transition matrix unpacking**  
   Make sure `calculate_transition_matrix(...)` assigns **all three** outputs:
   ```python
   transition_matrix, transition_classes, class_to_idx_tm = calculate_transition_matrix(
       all_historical_lulc_processed_paths, master_valid_mask, sorted_historical_years
   )
   print(f"Calculated transition matrix for {len(transition_classes)} classes")
   print("Transition Matrix Shape:", transition_matrix.shape)
   ```

2. **Duplicate inner loop in CA expansion**  
   Remove the unintended **second** `for expand_cls_id in expanding_classes_ordered:` loop to avoid double work and variable shadowing. Keep only **one** loop and use the recomputed `net_change_needed[expand_cls_id]` inside it.

3. **Per-class LEAS block is legacy**  
   The validation in that block expects a dict of per-class **binary** LEAS models (`leas_models[class_id]`). The current training builds **one** LEAS(change) binary and **one** RF multiclass. Either (a) implement one-vs-rest LEAS models, **or** (b) retire that block and validate directly on **hybrid potentials** and CA metrics.

4. **Guard CA if transition artifacts are missing**  
   If you skip transition matrix computation, set `WEIGHT_TRANSITION_MATRIX = 0.0` (or add a small guard) so CA runs without NameErrors.

5. **Naming drift in banners**  
   Update any “ENVIRONMENTAL-ONLY” messages to “LEAS(change) + RF(temporal + environmental)”.

---

## 7) Performance notes

- RF training can be memory-heavy for large rasters. Use the sample caps:
  - `RF_TRAINING_SUBSAMPLE_THRESHOLD` and `MAX_TOTAL_RF_TRAINING_SAMPLES`.
- Consider chunked prediction for very large extents (tile raster into windows).
- GPU is **not required**; the models are CPU-friendly. If using **CuPy**, it’s optional and used only where explicitly guarded.

---

## 8) Roadmap (ensemble + validation alignment)

- **Single-truth ensemble**: keep the **hybrid potential** as the canonical ensemble (LEAS + RF + optional transition prior).
- **Probability calibration** (optional): Platt/Isotonic for RF on a validation year.
- **Unified validation table**: one tidy CSV that includes Potentials, Argmax, and CA metrics side-by-side.
- **Horizon-aware tuning**: allow different weights for near vs far years if you introduce additional forecasters.
- **Config file**: consider moving key paths/knobs into a small `config.yaml` for repeatable runs.

---

## 9) Environment

- Python **3.10–3.12** recommended.
- Install dependencies:
  ```bash
  python -m venv .venv
  source .venv/bin/activate  # (Linux/macOS)  |  .venv\Scripts\activate (Windows)
  pip install -r requirements.txt
  ```

---

## 10) License

Choose a license (MIT/Apache-2.0). By default this README assumes MIT—update as needed.
