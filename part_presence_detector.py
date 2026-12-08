"""
CAD-to-Real Part Presence Verification (Problem Statement 1)

Compares a physical assembly photograph against a digital CAD render, a
per-part stencil mask, and a StencilValue -> PartName JSON mapping to identify
which CAD-visible parts are PRESENT vs ABSENT in the real image, and generates
annotated visual overlays highlighting present (green) and absent (red) parts.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


@dataclass
class PartResult:
    stencil_value: int
    name: str
    status: str  # "PRESENT", "ABSENT", or "OCCLUDED_IN_CAD"
    role: str    # "STRUCTURAL", "MOUNTED", "SILHOUETTE", or "OCCLUDED"
    confidence: float
    raw_pixels: int
    visible_pixels: int
    cad_bbox: Optional[List[int]]       # [y1, x1, y2, x2]
    aligned_bbox: Optional[List[int]]   # [y1, x1, y2, x2] in real image
    local_shift: Optional[List[int]]    # [dy, dx]
    metrics: Dict[str, float]


class PartPresenceDetector:
    """Multi-cue CAD-to-Real part presence detector with global+local alignment."""

    def __init__(
        self,
        min_visible_pixels: int = 100,
        large_part_area_thresh: int = 150_000,
        presence_threshold: float = 0.65,
        structural_recall_threshold: float = 0.70,
        max_global_shift: int = 20,
    ) -> None:
        self.min_visible_pixels = min_visible_pixels
        self.large_part_area_thresh = large_part_area_thresh
        self.presence_threshold = presence_threshold
        self.structural_recall_threshold = structural_recall_threshold
        self.max_global_shift = max_global_shift

    @staticmethod
    def _load_part_map(json_path: str) -> List[dict]:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            first_key = next(iter(data.keys()))
            return data[first_key]
        if isinstance(data, list):
            return data
        raise ValueError(f"Unsupported JSON schema in {json_path}")

    @staticmethod
    def _compute_gradients(gray: np.ndarray, sigma: float = 1.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        smooth = ndimage.gaussian_filter(gray, sigma)
        gx = ndimage.sobel(smooth, axis=1)
        gy = ndimage.sobel(smooth, axis=0)
        gmag = np.hypot(gx, gy)
        return smooth, gx, gy, gmag

    def _estimate_global_shift(
        self,
        fg_gx: np.ndarray,
        fg_gy: np.ndarray,
        fg_gm: np.ndarray,
        bg_gx: np.ndarray,
        bg_gy: np.ndarray,
        bg_gm: np.ndarray,
        fg_mask: np.ndarray,
    ) -> Tuple[int, int]:
        """Coarse global translation between CAD render and Real photo (4x downsampled)."""
        step = 4
        m_d = ndimage.binary_dilation(fg_mask[::step, ::step], iterations=1)
        ys, xs = np.where(m_d)
        if len(ys) == 0:
            return 0, 0
        y1, x1, y2, x2 = int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())

        fg_gx_d = fg_gx[::step, ::step][y1:y2 + 1, x1:x2 + 1]
        fg_gy_d = fg_gy[::step, ::step][y1:y2 + 1, x1:x2 + 1]
        fg_gm_d = fg_gm[::step, ::step][y1:y2 + 1, x1:x2 + 1]
        tw = fg_gm_d * m_d[y1:y2 + 1, x1:x2 + 1]
        tw_sum = float(tw.sum()) + 1e-8

        bg_gx_full = bg_gx[::step, ::step]
        bg_gy_full = bg_gy[::step, ::step]
        bg_gm_full = bg_gm[::step, ::step]
        H_d, W_d = bg_gm_full.shape

        r = self.max_global_shift // step
        best_sc, best_dy, best_dx = -1.0, 0, 0
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                by1, bx1 = y1 + dy, x1 + dx
                by2, bx2 = y2 + 1 + dy, x2 + 1 + dx
                if by1 < 0 or bx1 < 0 or by2 > H_d or bx2 > W_d:
                    continue
                dot = np.abs(
                    fg_gx_d * bg_gx_full[by1:by2, bx1:bx2]
                    + fg_gy_d * bg_gy_full[by1:by2, bx1:bx2]
                )
                sc = float((dot / (fg_gm_d * bg_gm_full[by1:by2, bx1:bx2] + 1e-6) * tw).sum() / tw_sum)
                sc -= 0.001 * float(np.hypot(dy, dx))
                if sc > best_sc:
                    best_sc, best_dy, best_dx = sc, dy * step, dx * step
        return best_dy, best_dx

    @staticmethod
    def _extract_clean_part(mask_2d: np.ndarray, sv: int) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]], int]:
        """Remove 1-2px anti-aliased stencil leakage via morphological opening."""
        raw = (mask_2d == sv)
        raw_px = int(raw.sum())
        if raw_px < 100:
            return None, None, raw_px

        ry, rx = np.where(raw)
        by1, bx1, by2, bx2 = int(ry.min()), int(rx.min()), int(ry.max()), int(rx.max())
        sub_raw = raw[by1:by2 + 1, bx1:bx2 + 1]

        # Morphological opening (erode 2 -> dilate 2) removes 1-2px anti-aliased fringes cleanly
        opened = ndimage.binary_opening(sub_raw, iterations=2)
        if int(opened.sum()) < 100:
            return None, None, raw_px

        cy, cx = np.where(opened)
        y1, x1 = by1 + int(cy.min()), bx1 + int(cx.min())
        y2, x2 = by1 + int(cy.max()), bx1 + int(cx.max())
        part_mask = opened[int(cy.min()):int(cy.max()) + 1, int(cx.min()):int(cx.max()) + 1]
        return part_mask, (y1, x1, y2, x2), raw_px

    def _refine_local_shift(
        self,
        y1: int,
        x1: int,
        part_mask: np.ndarray,
        t_gx: np.ndarray,
        t_gy: np.ndarray,
        t_gm: np.ndarray,
        w_dil: np.ndarray,
        bg_rgb: np.ndarray,
        bg_gx: np.ndarray,
        bg_gy: np.ndarray,
        bg_gm: np.ndarray,
        gdy: int,
        gdx: int,
        touches_bg: bool,
        box_eroded: Optional[np.ndarray],
    ) -> Tuple[int, int]:
        """Coarse-to-fine bounded search for local part alignment."""
        H, W = bg_gm.shape
        ph, pw = part_mask.shape
        search_r = 24 if touches_bg else 8

        def eval_shift(dy: int, dx: int) -> float:
            ay1, ax1 = y1 + dy, x1 + dx
            ay2, ax2 = ay1 + ph, ax1 + pw
            if ay1 < 0 or ax1 < 0 or ay2 > H or ax2 > W:
                return -1e9
            if touches_bg and box_eroded is not None:
                by1, bx1 = ay1 - gdy, ax1 - gdx
                by2, bx2 = ay2 - gdy, ax2 - gdx
                if by1 >= 0 and bx1 >= 0 and by2 <= H and bx2 <= W:
                    ov = float(box_eroded[by1:by2:2, bx1:bx2:2][part_mask[::2, ::2]].mean())
                    if ov > 0.15:
                        return -1e9
            b_gx = bg_gx[ay1:ay2:2, ax1:ax2:2]
            b_gy = bg_gy[ay1:ay2:2, ax1:ax2:2]
            b_gm = bg_gm[ay1:ay2:2, ax1:ax2:2]
            tgx_s, tgy_s, tgm_s, wd_s = t_gx[::2, ::2], t_gy[::2, ::2], t_gm[::2, ::2], w_dil[::2, ::2]
            dot = np.abs(tgx_s * b_gx + tgy_s * b_gy)
            ecos_c = float((dot / (tgm_s * b_gm + 1e-6) * tgm_s * wd_s).sum() / ((tgm_s * wd_s).sum() + 1e-6))
            chr_pen = 0.0
            if touches_bg:
                b_rgb_s = bg_rgb[ay1:ay2:2, ax1:ax2:2][part_mask[::2, ::2]]
                if len(b_rgb_s) > 0:
                    chr_med = float(np.median(b_rgb_s.max(axis=1) - b_rgb_s.min(axis=1)))
                    chr_pen = max(0.0, chr_med - 18.0) * 0.015
            return ecos_c - 0.003 * float(np.hypot(dy - gdy, dx - gdx)) - chr_pen

        # Coarse grid (step=4 for large search radius, step=2 otherwise)
        coarse_step = 4 if search_r > 12 else 2
        best_obj, best_dy, best_dx = -1e9, gdy, gdx
        for dy in range(gdy - search_r, gdy + search_r + 1, coarse_step):
            for dx in range(gdx - search_r, gdx + search_r + 1, coarse_step):
                obj = eval_shift(dy, dx)
                if obj > best_obj:
                    best_obj, best_dy, best_dx = obj, dy, dx

        # Fine refinement around coarse peak
        c_dy, c_dx = best_dy, best_dx
        for dy in range(c_dy - coarse_step, c_dy + coarse_step + 1, 2):
            for dx in range(c_dx - coarse_step, c_dx + coarse_step + 1, 2):
                obj = eval_shift(dy, dx)
                if obj > best_obj:
                    best_obj, best_dy, best_dx = obj, dy, dx

        return best_dy, best_dx

    def analyze(self, real_path: str, cad_path: str, mask_path: str, json_path: str) -> Tuple[List[PartResult], dict]:
        parts_meta = self._load_part_map(json_path)
        mask_arr = np.asarray(Image.open(mask_path))
        mask_2d = mask_arr[:, :, 0] if mask_arr.ndim == 3 else mask_arr
        fg_rgb = np.asarray(Image.open(cad_path))[:, :, :3].astype(np.float32)
        bg_rgb = np.asarray(Image.open(real_path))[:, :, :3].astype(np.float32)

        if fg_rgb.shape[:2] != mask_2d.shape or bg_rgb.shape[:2] != mask_2d.shape:
            # Resize Real image to match CAD/Mask resolution if needed
            bg_img_pil = Image.open(real_path).convert("RGB").resize((mask_2d.shape[1], mask_2d.shape[0]), Image.BILINEAR)
            bg_rgb = np.asarray(bg_img_pil, dtype=np.float32)

        _, fg_gx, fg_gy, fg_gm = self._compute_gradients(fg_rgb.mean(axis=2))
        bg_s, bg_gx, bg_gy, bg_gm = self._compute_gradients(bg_rgb.mean(axis=2))

        gdy, gdx = self._estimate_global_shift(fg_gx, fg_gy, fg_gm, bg_gx, bg_gy, bg_gm, mask_2d > 0)

        # Identify main structural housing (largest stencil region) for collision guard
        vals, cnts = np.unique(mask_2d, return_counts=True)
        fg_vals = vals[vals > 0]
        box_sv = int(fg_vals[np.argmax(cnts[vals > 0])]) if len(fg_vals) > 0 else -1
        box_eroded = ndimage.binary_erosion(mask_2d == box_sv, iterations=4) if box_sv > 0 else None

        H, W = mask_2d.shape
        results: List[PartResult] = []
        clean_masks_by_sv: Dict[int, Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[int, int, int, int]]] = {}

        for entry in parts_meta:
            sv = int(entry["StencilValue"])
            name = str(entry["Name"])
            part_mask, bbox, raw_px = self._extract_clean_part(mask_2d, sv)

            if part_mask is None or bbox is None or int(part_mask.sum()) < self.min_visible_pixels:
                results.append(
                    PartResult(
                        stencil_value=sv,
                        name=name,
                        status="OCCLUDED_IN_CAD",
                        role="OCCLUDED",
                        confidence=0.0,
                        raw_pixels=raw_px,
                        visible_pixels=0 if part_mask is None else int(part_mask.sum()),
                        cad_bbox=None,
                        aligned_bbox=None,
                        local_shift=None,
                        metrics={},
                    )
                )
                continue

            y1, x1, y2, x2 = bbox
            ph, pw = part_mask.shape
            vis_px = int(part_mask.sum())

            # Large structural body (e.g. Box, Side Cover)
            if ph * pw > self.large_part_area_thresh:
                step = 4
                pm_d = (mask_2d[::step, ::step] == sv)
                b_d = pm_d ^ ndimage.binary_erosion(pm_d, iterations=1)
                # Shift boundary by global shift
                sy_off, sx_off = gdy // step, gdx // step
                bg_e_dil = ndimage.binary_dilation(bg_gm[::step, ::step] > 15.0, iterations=3)
                bys, bxs = np.where(b_d)
                tys = np.clip(bys + sy_off, 0, bg_e_dil.shape[0] - 1)
                txs = np.clip(bxs + sx_off, 0, bg_e_dil.shape[1] - 1)
                bnd_recall = float(bg_e_dil[tys, txs].mean()) if len(bys) > 0 else 0.0
                status = "PRESENT" if bnd_recall >= self.structural_recall_threshold else "ABSENT"
                aligned_bbox = [max(0, y1 + gdy), max(0, x1 + gdx), min(H - 1, y2 + gdy), min(W - 1, x2 + gdx)]
                results.append(
                    PartResult(
                        stencil_value=sv,
                        name=name,
                        status=status,
                        role="STRUCTURAL",
                        confidence=round(bnd_recall, 4),
                        raw_pixels=raw_px,
                        visible_pixels=vis_px,
                        cad_bbox=[y1, x1, y2, x2],
                        aligned_bbox=aligned_bbox,
                        local_shift=[gdy, gdx],
                        metrics={"boundary_edge_recall": round(bnd_recall, 4)},
                    )
                )
                clean_masks_by_sv[sv] = (part_mask, bbox, tuple(aligned_bbox))  # type: ignore
                continue

            # Determine if part sits on outer silhouette (touches background sv == 0)
            pad_b = 6
            py1, px1 = max(0, y1 - pad_b), max(0, x1 - pad_b)
            py2, px2 = min(H, y2 + pad_b + 1), min(W, x2 + pad_b + 1)
            sub_m_pad = mask_2d[py1:py2, px1:px2]
            dil_p = ndimage.binary_dilation(sub_m_pad == sv, iterations=4) & (sub_m_pad != sv)
            touches_bg = float((sub_m_pad[dil_p] == 0).mean()) > 0.25 if dil_p.sum() > 0 else False

            t_gx = fg_gx[y1:y2 + 1, x1:x2 + 1]
            t_gy = fg_gy[y1:y2 + 1, x1:x2 + 1]
            t_gm = fg_gm[y1:y2 + 1, x1:x2 + 1]
            w_dil = ndimage.binary_dilation(part_mask, iterations=3).astype(np.float32)

            best_dy, best_dx = self._refine_local_shift(
                y1, x1, part_mask, t_gx, t_gy, t_gm, w_dil,
                bg_rgb, bg_gx, bg_gy, bg_gm, gdy, gdx, touches_bg, box_eroded
            )

            ay1 = max(0, min(H - ph, y1 + best_dy))
            ax1 = max(0, min(W - pw, x1 + best_dx))
            ay2, ax2 = ay1 + ph, ax1 + pw

            b_gx = bg_gx[ay1:ay2, ax1:ax2]
            b_gy = bg_gy[ay1:ay2, ax1:ax2]
            b_gm = bg_gm[ay1:ay2, ax1:ax2]
            b_img = bg_s[ay1:ay2, ax1:ax2]
            b_rgb_p = bg_rgb[ay1:ay2, ax1:ax2]

            inner = ndimage.binary_erosion(part_mask, iterations=5)
            if int(inner.sum()) < 40:
                inner = ndimage.binary_erosion(part_mask, iterations=2)
            if int(inner.sum()) == 0:
                inner = part_mask

            # Cue 1: CAD Edge Recall
            cad_thresh = max(8.0, float(np.percentile(t_gm[w_dil > 0], 75)))
            cad_edges = (t_gm > cad_thresh) & (w_dil > 0)
            real_edges = ndimage.binary_dilation(b_gm > 10.0, iterations=2)
            erec = float(real_edges[cad_edges].mean()) if cad_edges.sum() > 0 else 0.0

            # Cue 2: Interior Gradient Orientation Alignment
            dot_in = np.abs(t_gx * b_gx + t_gy * b_gy)
            ecore = float((dot_in / (t_gm * b_gm + 1e-6) * t_gm * inner).sum() / ((t_gm * inner).sum() + 1e-6))

            # Cue 3: Interior Intensity Dynamic Range (3D relief & shading)
            in_dr = float(np.percentile(b_img[inner], 95) - np.percentile(b_img[inner], 5))

            # Cue 4: Material Chroma Consistency (detects non-metallic background clutter on outer edge)
            rgb_in = b_rgb_p[inner]
            chr_med = float(np.median(rgb_in.max(axis=1) - rgb_in.min(axis=1)))

            score = 0.55 * erec + 0.25 * ecore + 0.20 * min(1.0, in_dr / 55.0)
            if touches_bg and chr_med > 25.0:
                score *= 0.4

            status = "PRESENT" if score >= self.presence_threshold else "ABSENT"
            results.append(
                PartResult(
                    stencil_value=sv,
                    name=name,
                    status=status,
                    role="SILHOUETTE" if touches_bg else "MOUNTED",
                    confidence=round(score, 4),
                    raw_pixels=raw_px,
                    visible_pixels=vis_px,
                    cad_bbox=[y1, x1, y2, x2],
                    aligned_bbox=[ay1, ax1, ay2 - 1, ax2 - 1],
                    local_shift=[best_dy, best_dx],
                    metrics={
                        "cad_edge_recall": round(erec, 4),
                        "interior_edge_cos": round(ecore, 4),
                        "interior_dyn_range": round(in_dr, 2),
                        "chroma_median": round(chr_med, 2),
                    },
                )
            )
            clean_masks_by_sv[sv] = (part_mask, bbox, (ay1, ax1, ay2 - 1, ax2 - 1))

        summary = {
            "global_shift": [gdy, gdx],
            "total_parts_in_json": len(results),
            "visible_in_cad": sum(1 for r in results if r.status != "OCCLUDED_IN_CAD"),
            "present_count": sum(1 for r in results if r.status == "PRESENT"),
            "absent_count": sum(1 for r in results if r.status == "ABSENT"),
            "occluded_count": sum(1 for r in results if r.status == "OCCLUDED_IN_CAD"),
        }
        return results, summary, clean_masks_by_sv  # type: ignore

    @staticmethod
    def save_visualization(
        real_path: str,
        cad_path: str,
        results: List[PartResult],
        summary: dict,
        clean_masks_by_sv: dict,
        out_image_path: str,
        title_prefix: str = "",
    ) -> None:
        """Render side-by-side Real & CAD visualization highlighting Present (green) and Absent (red) parts."""
        real_arr = np.asarray(Image.open(real_path).convert("RGB")).copy()
        cad_arr = np.asarray(Image.open(cad_path).convert("RGB")).copy()
        H, W, _ = cad_arr.shape
        if real_arr.shape[:2] != (H, W):
            real_arr = np.asarray(Image.open(real_path).convert("RGB").resize((W, H), Image.BILINEAR)).copy()

        # Paint semi-transparent masks and crisp contours for non-structural parts + contours for structural
        for r in results:
            if r.status == "OCCLUDED_IN_CAD" or r.stencil_value not in clean_masks_by_sv:
                continue
            part_mask, (cy1, cx1, cy2, cx2), (ay1, ax1, ay2, ax2) = clean_masks_by_sv[r.stencil_value]
            color = np.array([40, 220, 90], dtype=np.float32) if r.status == "PRESENT" else np.array([245, 50, 50], dtype=np.float32)
            border_c = np.array([0, 255, 80], dtype=np.uint8) if r.status == "PRESENT" else np.array([255, 40, 40], dtype=np.uint8)

            border = part_mask ^ ndimage.binary_erosion(part_mask, iterations=4)
            alpha = 0.08 if r.role == "STRUCTURAL" else 0.30

            # CAD overlay
            cad_roi = cad_arr[cy1:cy2 + 1, cx1:cx2 + 1]
            cad_roi[part_mask] = (cad_roi[part_mask] * (1 - alpha) + color * alpha).astype(np.uint8)
            cad_roi[border] = border_c

            # Real overlay (at aligned bbox)
            real_roi = real_arr[ay1:ay2 + 1, ax1:ax2 + 1]
            pm_h, pm_w = min(part_mask.shape[0], real_roi.shape[0]), min(part_mask.shape[1], real_roi.shape[1])
            pm_crop = part_mask[:pm_h, :pm_w]
            bd_crop = border[:pm_h, :pm_w]
            real_roi[:pm_h, :pm_w][pm_crop] = (real_roi[:pm_h, :pm_w][pm_crop] * (1 - alpha) + color * alpha).astype(np.uint8)
            real_roi[:pm_h, :pm_w][bd_crop] = border_c

        # Build clean Matplotlib figure with labels & legend
        fig, axes = plt.subplots(1, 2, figsize=(18, 8.5), dpi=130)
        fig.patch.set_facecolor("#111318")

        for ax, img_arr, subtitle in [
            (axes[0], real_arr, "Real Image (Aligned Detections)"),
            (axes[1], cad_arr, "Digital CAD Image (Mask Reference)"),
        ]:
            ax.imshow(img_arr)
            ax.set_title(subtitle, color="white", fontsize=13, fontweight="bold", pad=10)
            ax.axis("off")

        # Annotate non-structural parts with collision-avoidant label placement
        def _short_label(name: str) -> str:
            return name.replace("hex nut style 1 gradeab_iso-7_BRep_", "hex_nut_")

        def _place_labels(ax, is_real: bool) -> None:
            # Sort top-to-bottom so greedy vertical nudging stays deterministic
            items = [r for r in results if r.status != "OCCLUDED_IN_CAD" and r.role != "STRUCTURAL"]
            items.sort(key=lambda r: (r.aligned_bbox[0] if is_real else r.cad_bbox[0]))  # type: ignore
            placed_boxes: List[Tuple[int, int, int, int]] = []

            for r in items:
                is_abs = (r.status == "ABSENT")
                edge_c = "#ff3b3b" if is_abs else "#2ee66b"
                box_fc = "#5c0f0f" if is_abs else "#0b3b1e"
                y1, x1, y2, x2 = (r.aligned_bbox if is_real else r.cad_bbox)  # type: ignore
                if is_abs:
                    rect = mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=edge_c, linewidth=2.2, linestyle="--")
                    ax.add_patch(rect)

                short = _short_label(r.name)
                if is_real:
                    txt = f"{'MISSING: ' if is_abs else ''}{short} ({r.confidence:.2f})"
                else:
                    txt = f"{'ABSENT: ' if is_abs else ''}{short}"

                # Washers go below the part; bolts/nuts go above, then nudge vertically if overlapping
                is_washer = "washer" in r.name.lower()
                lx = max(20, min(W - 420, x1))
                ly = min(H - 35, y2 + 45) if is_washer else max(45, y1 - 16)
                lw_est = len(txt) * 19 + 40
                lh_est = 62

                for _ in range(12):
                    conflict = False
                    for px1, py1, px2, py2 in placed_boxes:
                        if not (lx + lw_est < px1 or lx > px2 or ly + lh_est < py1 or ly > py2):
                            conflict = True
                            break
                    if not conflict:
                        break
                    ly = ly + (lh_est + 8) if is_washer else ly - (lh_est + 8)
                    ly = max(30, min(H - 35, ly))

                placed_boxes.append((lx, ly, lx + lw_est, ly + lh_est))
                ax.text(
                    lx,
                    ly,
                    txt,
                    color="white",
                    fontsize=7.5 if not is_abs else 8.5,
                    fontweight="bold" if is_abs else "normal",
                    zorder=6 if is_abs else 5,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor=box_fc, edgecolor=edge_c, alpha=0.88, lw=1.2),
                )

        _place_labels(axes[0], is_real=True)
        _place_labels(axes[1], is_real=False)

        absent_names = [r.name for r in results if r.status == "ABSENT"]
        absent_str = ", ".join(absent_names) if absent_names else "None"
        header = (
            f"{title_prefix}Part Presence Check | Visible in CAD: {summary['visible_in_cad']} | "
            f"Present: {summary['present_count']} | Absent: {summary['absent_count']} | "
            f"Occluded in CAD View: {summary['occluded_count']}\n"
            f"Absent Parts: {absent_str}"
        )
        fig.suptitle(header, color="white", fontsize=12, fontweight="bold", y=0.98)

        present_patch = mpatches.Patch(color="#2ee66b", label=f"Present in Real ({summary['present_count']})")
        absent_patch = mpatches.Patch(color="#ff3b3b", label=f"Absent in Real ({summary['absent_count']})")
        fig.legend(
            handles=[present_patch, absent_patch],
            loc="lower center",
            ncol=2,
            frameon=True,
            facecolor="#1e222b",
            edgecolor="#444",
            labelcolor="white",
            fontsize=11,
        )
        plt.tight_layout(rect=[0, 0.05, 1, 0.92])
        os.makedirs(os.path.dirname(os.path.abspath(out_image_path)), exist_ok=True)
        fig.savefig(out_image_path, facecolor=fig.get_facecolor())
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CAD parts presence in Real image.")
    parser.add_argument("--real", required=True, help="Path to Real image (e.g., BG_00.png / *_Real.jpeg)")
    parser.add_argument("--cad", required=True, help="Path to CAD image (e.g., FG_00.png / *_CAD.png)")
    parser.add_argument("--mask", required=True, help="Path to Mask image (e.g., Mask_00_00.bmp / *_Mask.png)")
    parser.add_argument("--json", required=True, help="Path to PartNamesToPixelMap JSON (e.g., 0000.json)")
    parser.add_argument("--out-dir", default="outputs/run", help="Directory to write overlay.png and report.json")
    parser.add_argument("--title", default="", help="Optional title prefix for visualization")
    args = parser.parse_args()

    detector = PartPresenceDetector()
    results, summary, clean_masks = detector.analyze(args.real, args.cad, args.mask, args.json)

    os.makedirs(args.out_dir, exist_ok=True)
    report_path = os.path.join(args.out_dir, "report.json")
    vis_path = os.path.join(args.out_dir, "comparison_overlay.png")

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "parts": [asdict(r) for r in results]}, f, indent=2)

    detector.save_visualization(
        args.real, args.cad, results, summary, clean_masks, vis_path,
        title_prefix=f"{args.title} — " if args.title else "",
    )

    print(f"[{args.title or args.real}] Present={summary['present_count']} | Absent={summary['absent_count']} | Occluded={summary['occluded_count']}")
    for r in results:
        if r.status != "OCCLUDED_IN_CAD":
            print(f"  {r.status:7s} | sv={r.stencil_value:2d} | {r.name:40s} | conf={r.confidence:.3f} | {r.metrics}")
    print(f"Saved report -> {report_path}")
    print(f"Saved overlay -> {vis_path}")


if __name__ == "__main__":
    main()
