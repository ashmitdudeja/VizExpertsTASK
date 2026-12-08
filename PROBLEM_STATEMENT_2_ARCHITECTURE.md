# Problem Statement 2: High-Level Architecture for Part Location & Dimension Verification

## 1. Problem Overview & Key Challenges
While **Problem Statement 1** verifies whether each CAD part is *present* or *absent* in the real image, **Problem Statement 2** asks whether each *present* part is at the **correct location** and has the **correct dimensions** relative to the digital CAD model.

Observations from the assignment dataset highlight why naive 2D pixel-box comparison is insufficient:
1. **Camera Pose & Perspective Parallax (`TestCase2` & `TestCase1`)**: Small differences in camera viewpoint or focal length shift protruding parts (e.g., `Bolts_M10_1`, `Bolts_M10_5` in `TestCase2`) and change projected 2D pixel sizes even when the physical part is valid.
2. **Scale & Metric Ambiguity**: A 2D image alone has no absolute scale (`mm/pixel`) without either camera intrinsics + 3D CAD geometry or a known reference datum (e.g., the `Box` / `Side cover` dimensions).
3. **Subtle Misplacement & Sizing Errors (`BG_00_TestImage2.png`)**: In `BG_00_TestImage2.png`, the top-right bolt and washer (`hex nut ...1.021` and `large_washer_1`) are present, but displaced and enlarged/rotated relative to the CAD specification.
4. **Occlusions & Appearance Domain Gap**: Real metallic surfaces exhibit specular highlights, stamped markings, and lighting shadows absent in CAD renders, requiring geometry/segmentation-first methods rather than raw RGB pixel matching.

---

## 2. End-to-End High-Level Architecture

```
+-----------------------------------------------------------------------------------+
|                                  INPUTS                                           |
|  Real Photo (I_real)  |  3D CAD Model / Render (I_cad) + Mask + JSON  |  Camera K |
+-----------------------------------------------------------------------------------+
            |                                   |                           |
            v                                   v                           v
+-----------------------------------------------------------------------------------+
| STAGE 1: Global Datum Alignment & 6-DoF / Planar Pose Registration                |
|  - Register primary structural body ("Box" / "Side cover") from CAD to I_real     |
|  - 3D path: SuperPoint/LightGlue + PnP / Render-and-Compare (FoundationPose)      |
|  - 2D fallback: Planar Homography H_face per mounting face using edges/slots      |
+-----------------------------------------------------------------------------------+
            |
            v
+-----------------------------------------------------------------------------------+
| STAGE 2: CAD-Prompted Instance Segmentation of Real Parts                         |
|  - Project CAD part masks/bboxes through solved pose -> prompts for SAM 2         |
|  - Extract exact pixel silhouette M_real of each physical part in I_real          |
|  - Separate overlapping sub-assemblies (e.g., hex nut vs. washer) via DINOv2/edge |
+-----------------------------------------------------------------------------------+
            |
            v
+-----------------------------------------------------------------------------------+
| STAGE 3: Metric Scale Recovery & Planar/3D Unprojection                           |
|  - Convert pixel measurements to physical units (mm) via known CAD datum scale    |
|  - Ray-plane intersection onto CAD mounting surface (or homography rectification) |
+-----------------------------------------------------------------------------------+
            |
            v
+-----------------------------------------------------------------------------------+
| STAGE 4: Location & Dimension Metrology Engine                                    |
|  - Location: Metric centroid offset (dx, dy), IoU, Chamfer contour distance       |
|  - Dimension: OBB / Min-Enclosing-Circle / Fitted-Hex major-minor axes & area     |
|  - Optional 3D Depth (RGB-D / Multi-view): Z-height & bolt seating check via ICP  |
+-----------------------------------------------------------------------------------+
            |
            v
+-----------------------------------------------------------------------------------+
| STAGE 5: Tolerance Evaluation & Inspection Reporting                              |
|  - Compare against BOM/CAD tolerances (e.g., +/-1.5 mm position, +/-5% size)      |
|  - Classify: PASS | LOCATION_ERROR | DIMENSION_ERROR | BOTH | ABSENT | OCCLUDED   |
|  - Output: Wireframe + vector-arrow visual overlay & JSON/CSV metrology report    |
+-----------------------------------------------------------------------------------+
```

---

## 3. Detailed Stage Breakdown

### Stage 1: Global Datum Alignment & Pose Registration
To separate **camera misalignment** from **physical assembly error**, all measurements must be anchored to the primary structural datum (`Box` / `Side cover`):
- **When 3D CAD + Camera Intrinsics $K$ are available**:
  - Estimate the global 6-DoF pose $(R, t) \in SE(3)$ of the main assembly using feature matching (**SuperPoint + LightGlue**) or CAD-to-Real render-and-compare (**FoundationPose / MegaPose**) weighted on structural edges and slotted cutouts.
  - Re-render the CAD depth, normals, and stencil mask from $(R, t)$ so the CAD projection is geometrically locked to $I_{\text{real}}$.
- **When only 2D CAD image + Mask are available**:
  - Segment the structural faces (`Box`, `Side cover`) and solve a **per-plane Homography $H_{\text{face}}$** (via RANSAC on structural corners, edges, and slots). Rectifying $I_{\text{real}}$ into the CAD face plane removes perspective foreshortening and global shift.

### Stage 2: CAD-Prompted Real Part Segmentation
PS1 verifies presence inside a search window; PS2 requires the **exact boundary of the real part**:
- Use the pose-aligned CAD bounding box (expanded by expected tolerance margin, e.g., +25%) and centroid as box/point prompts to **SAM 2** (Segment Anything Model 2) on $I_{\text{real}}$.
- For nested parts (e.g., `hex nut` sitting atop `large_washer`), run hierarchical prompting: segment the outer washer contour first, then subtract/prompt the inner nut facet mask using CAD-guided edge snapping or a fine-tuned lightweight instance segmenter (**YOLOv8-Seg / Mask R-CNN** trained on synthetic CAD-rendered domain-randomized views).
- Filter candidate masks using **DINOv2** / **HOG** structural similarity against the CAD crop to prevent latching onto background shadows or empty holes.

### Stage 3: Metric Scale Recovery & Unprojection
- **3D Unprojection**: Cast rays $r = K^{-1}[u, v, 1]^T$ from each segmented real pixel $(u, v) \in M_{\text{real}}$ and intersect them with the CAD mounting surface plane (known from $(R, t)$), yielding real-world 3D coordinates $(X, Y, Z)$ in millimeters.
- **2D Datum Calibration (No $K$)**: Compute pixel-to-millimeter scale $s = \frac{L_{\text{CAD, mm}}}{L_{\text{CAD, px}}}$ directly from the CAD `Box` width/height in the rectified plane.

### Stage 4: Location & Dimension Deviation Quantification
For each verified-present part $i$, compare its aligned real mask $M_{\text{real}, i}$ against its expected CAD mask $M_{\text{cad}, i}$:

1. **Location Metrics**:
   - **Centroid Offset**: $\Delta \mathbf{c}_i = (\Delta x_i, \Delta y_i)$ in mm, and Euclidean error $e_{\text{loc}} = \|\Delta \mathbf{c}_i\|_2$.
   - **Mask Overlap (IoU)** & **Bidirectional Chamfer Distance**: Measures both translation and shape mismatch on the mounting plane.
   - **Orientation Error ($\Delta \theta_i$)**: Fit principal axes or a 6-sided polygon to hex heads/brackets to detect rotational misalignment (if keyed/indexed).

2. **Dimension Metrics**:
   - **Equivalent Diameter / Area Ratio**: $r_d = \sqrt{\text{Area}_{\text{real}} / \text{Area}_{\text{cad}}}$ (detects wrong fastener gauge, e.g., M8 vs. M10, or oversized washer as in `BG_00_TestImage2.png`).
   - **Oriented Bounding Box (OBB) Axes**: Compare `(major_axis_real, minor_axis_real)` vs. `(major_axis_cad, minor_axis_cad)` in mm to detect wrong bolt length (on protruding side bolts like `Bolts_M10_1/5`) or deformed/bent brackets.
   - **Aspect Ratio Deviation**: $|\text{AR}_{\text{real}} - \text{AR}_{\text{cad}}|$.

3. **Out-of-Plane / Z-Dimension Extension (Multi-View or RGB-D)**:
   - A single 2D monocular view cannot reliably measure Z-axis protrusion orthogonal to the camera optical axis (e.g., an under-tightened bolt sticking out toward the camera).
   - Adding either **2+ calibrated camera views (triangulation)** or an **industrial RGB-D camera** enables point-cloud ICP against the CAD mesh to verify Z-height and flush seating.

### Stage 5: Tolerance Engine & Visual Reporting
- Map each part class (e.g., `M8_Bolt`, `M10_Bolt`, `Large_Washer`, `Side_Cover`) to engineering tolerances:
  - Position tolerance: $\tau_{\text{pos}}$ (e.g., $\pm 1.5\text{ mm}$ or $\le 5\%$ of part diameter)
  - Dimension tolerance: $\tau_{\text{dim}}$ (e.g., $\pm 8\%$ diameter/length)
  - Minimum aligned IoU: $\tau_{\text{IoU}}$ (e.g., $0.80$)
- **Decision Matrix**:
  - `PASS`: $e_{\text{loc}} \le \tau_{\text{pos}}$ and $|r_d - 1| \le \tau_{\text{dim}}$
  - `LOCATION_ERROR`: $e_{\text{loc}} > \tau_{\text{pos}}$ only
  - `DIMENSION_ERROR`: $|r_d - 1| > \tau_{\text{dim}}$ only
  - `LOCATION_AND_DIMENSION_ERROR`: both violated (e.g., `BG_00_TestImage2.png`)
- **Output Dashboard**: Overlay CAD expected wireframe (cyan dashed) vs. real detected contour (green/amber) with displacement arrows $(\Delta x, \Delta y)$ and percentage size callouts, paired with a machine-readable JSON/CSV metrology report.

---

## 4. Mapping to Dataset Example (`BG_00_TestImage2.png`)
In `BG_00_TestImage2.png`, our PS1 detector confirms that `hex nut style 1 gradeab_iso-7_BRep_1.021` and `large_washer_1` are **PRESENT** (confidence `0.82`), whereas the PS2 metrology stage would inspect their segmented real contours against the CAD mask and flag **both** as **`LOCATION_AND_DIMENSION_ERROR`** due to their enlarged diameter and shifted/tilted mounting position.
