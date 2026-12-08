# VizExperts AI Developer Intern Assignment

Solution for **Problem Statement 1** (CAD-to-Real Part Presence Verification) and **Problem Statement 2** (High-Level Architecture for Location & Dimension Verification).

## Final Output Results

![Final Output Results](outputs/final_output_results.jpg)

| Test Case | Visible in CAD | Present | Absent | Occluded in CAD | Detected Absent Parts |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `TC1_BG_00` (Reference) | 14 | 13 | 1 | 18 | `hex nut style 1 gradeab_iso-7_BRep_1.003` *(left-edge sliver hidden by camera angle)* |
| `TC1_TestImage` | 14 | 11 | 3 | 18 | `large_washer_1`, `hex nut style 1 gradeab_iso-7_BRep_1.021`, `...1.003` |
| `TC1_TestImage2` | 14 | 13 | 1 | 18 | `...1.003` *(top-right bolt & washer present, though shifted/enlarged)* |
| `TC1_TestImage3` | 14 | 12 | 2 | 18 | `hex nut style 1 gradeab_iso-7_BRep_1.017` *(washer remains present)*, `...1.003` |
| `TC2_BG_00` | 8 | 6 | 2 | 24 | `Bolts_M8_2`, `Bolts_M8_1` *(empty top plate holes)* |

## Project Structure

- `part_presence_detector.py` — Core CAD-to-Real part presence detector (`PartPresenceDetector`) and CLI.
- `run_all_cases.py` — Batch runner executing the detector across all `TestCase1` (`BG_00.png`, `BG_00_TestImage.png`, `BG_00_TestImage2.png`, `BG_00_TestImage3.png`) and `TestCase2` (`BG_00.png`) samples, plus combined summary generation.
- `PROBLEM_STATEMENT_2_ARCHITECTURE.md` — Detailed 5-stage architecture for Problem Statement 2.
- `requirements.txt` — Python dependencies.
- `data/` — Assignment dataset (`TestCase1` in `data/` and `TestCase2` in `data/TestCase2/`).
- `outputs/` — Generated per-case overlays (`comparison_overlay.png`), JSON part reports (`report.json`), `all_summaries.json`, and combined `final_output_results.png` / `final_output_results.jpg`.

## Approach Summary (Problem Statement 1)

1. **Anti-Aliased Stencil Denoising**: `Mask_00_00.bmp` stores part `StencilValue` IDs in channel 0 (`R`), with 1–2 px anti-aliasing leakage from occluded parts. Morphological opening (`ndimage.binary_opening`, 2 iterations) separates genuinely CAD-visible parts from occluded parts (`OCCLUDED_IN_CAD`).
2. **Global + Bounded Local Alignment**: Coarse global translation is estimated using oriented gradient alignment across the CAD assembly, followed by a bounded coarse-to-fine local alignment per part (with a structural-body overlap guard and material chroma check for silhouette-protruding parts).
3. **Multi-Cue Verification**:
   - **Large Structural Parts** (`box`, `Side cover-1`): Verified via aligned silhouette boundary edge recall.
   - **Mounted / Protruding Fasteners**: Scored using a composite metric combining **CAD edge recall** (distinguishes empty bolt holes from raised hex bolts), **interior oriented edge alignment** (catches masked/scribbled-over regions like `BG_00_TestImage3.png`), **interior intensity dynamic range** (3D shading/relief), and **material chroma consistency**.
4. **Visualization**: Generates side-by-side Real & CAD images highlighting **Present** parts in green and **Absent** parts in red with confidence scores and bounding boxes.

## Setup & Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run on all test cases:
```bash
python run_all_cases.py
```

Run on a single custom sample:
```bash
python part_presence_detector.py \
  --real path/to/Real.jpeg \
  --cad path/to/CAD.png \
  --mask path/to/Mask.png \
  --json path/to/PartNamesToPixelMap.json \
  --out-dir outputs/custom \
  --title "Sample Check"
```
