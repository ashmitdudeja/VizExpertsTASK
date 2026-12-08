"""Batch runner for all TestCase1 and TestCase2 sample images."""

import json
import os
import time
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from part_presence_detector import PartPresenceDetector


CASES = [
    ("TC1_BG_00", "TestCase1 - BG_00 (Reference)", "data/BG_00.png", "data/FG_00.png", "data/Mask_00_00.bmp", "data/0000.json"),
    ("TC1_TestImage", "TestCase1 - TestImage (Bolt+Washer Removed)", "data/BG_00_TestImage.png", "data/FG_00.png", "data/Mask_00_00.bmp", "data/0000.json"),
    ("TC1_TestImage2", "TestCase1 - TestImage2 (Bolt+Washer Shifted/Resized)", "data/BG_00_TestImage2.png", "data/FG_00.png", "data/Mask_00_00.bmp", "data/0000.json"),
    ("TC1_TestImage3", "TestCase1 - TestImage3 (Top-Left Bolt Head Masked)", "data/BG_00_TestImage3.png", "data/FG_00.png", "data/Mask_00_00.bmp", "data/0000.json"),
    ("TC2_BG_00", "TestCase2 - BG_00 (2 Top Plate Bolts Missing)", "data/TestCase2/BG_00.png", "data/TestCase2/FG_00.png", "data/TestCase2/Mask_00_00.bmp", "data/TestCase2/0000.json"),
]


def _render_summary_banner(all_summaries: dict, width_px: int) -> Image.Image:
    """Render a crisp dark-theme summary header + results table banner."""
    fig, ax = plt.subplots(figsize=(width_px / 150.0, 3.8), dpi=150)
    fig.patch.set_facecolor("#0f1218")
    ax.set_facecolor("#0f1218")
    ax.axis("off")

    ax.text(
        0.5, 0.90,
        "CAD-to-Real Part Presence Verification — Final Output Summary",
        color="white", fontsize=17, fontweight="bold", ha="center", va="top",
        transform=ax.transAxes,
    )
    ax.text(
        0.5, 0.78,
        "Green = Present in Real & CAD   |   Red = Absent in Real Image   |   Morphological Stencil Denoising + Global/Local Alignment + Multi-Cue Scoring",
        color="#9fb0c7", fontsize=10.5, ha="center", va="top",
        transform=ax.transAxes,
    )

    col_labels = ["Test Case", "Visible in CAD", "Present", "Absent", "Occluded", "Detected Absent Parts"]
    rows = []
    for slug, _title, *_ in CASES:
        entry = all_summaries[slug]
        s = entry["summary"]
        abs_list = [n.replace("hex nut style 1 gradeab_iso-7_BRep_", "hex_nut_") for n in entry["absent_parts"]]
        abs_str = ", ".join(abs_list) if abs_list else "None"
        rows.append([
            slug,
            str(s["visible_in_cad"]),
            str(s["present_count"]),
            str(s["absent_count"]),
            str(s["occluded_count"]),
            abs_str,
        ])

    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        cellLoc="center",
        loc="bottom",
        bbox=[0.02, 0.04, 0.96, 0.64],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    col_widths = [0.14, 0.10, 0.08, 0.08, 0.08, 0.52]
    for (r, c), cell in tbl.get_celld().items():
        cell.set_width(col_widths[c])
        cell.set_edgecolor("#2c3342")
        if r == 0:
            cell.set_facecolor("#1d2432")
            cell.set_text_props(color="#e5ecf6", fontweight="bold")
        else:
            cell.set_facecolor("#151a24" if r % 2 == 1 else "#181e2a")
            color = "#ff6b6b" if c in (3, 5) else ("#51cf66" if c == 2 else "#dce4f0")
            cell.set_text_props(color=color, fontweight="bold" if c in (0, 2, 3) else "normal")

    plt.tight_layout(pad=0.3)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(buf)


def combine_overlays(
    image_paths: list[str],
    out_png: str,
    all_summaries: dict | None = None,
    out_jpg: str | None = None,
    gap_px: int = 16,
) -> None:
    """Stack summary banner and all case comparison overlays vertically into single PNG/JPG files."""
    imgs = [Image.open(p).convert("RGB") for p in image_paths]
    target_w = max(im.width for im in imgs)
    resized = []
    if all_summaries:
        resized.append(_render_summary_banner(all_summaries, target_w))
    for im in imgs:
        if im.width != target_w:
            new_h = int(round(im.height * (target_w / im.width)))
            im = im.resize((target_w, new_h), Image.Resampling.LANCZOS)
        resized.append(im)

    total_h = sum(im.height for im in resized) + gap_px * (len(resized) - 1)
    canvas = Image.new("RGB", (target_w, total_h), (34, 38, 48))
    y = 0
    for im in resized:
        canvas.paste(im, (0, y))
        y += im.height + gap_px
    canvas.save(out_png, optimize=True)
    if out_jpg:
        # Save a crisp, lightweight JPEG (< 3 MB) for portals with strict upload size limits
        jpg_w = 1800
        jpg_h = int(round(canvas.height * (jpg_w / canvas.width)))
        canvas.resize((jpg_w, jpg_h), Image.Resampling.LANCZOS).save(out_jpg, quality=92, optimize=True)


def main() -> None:
    detector = PartPresenceDetector()
    all_summaries = {}
    overlay_paths = []

    for slug, title, real_p, cad_p, mask_p, json_p in CASES:
        t0 = time.perf_counter()
        results, summary, clean_masks = detector.analyze(real_p, cad_p, mask_p, json_p)
        out_dir = os.path.join("outputs", slug)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "parts": [asdict(r) for r in results]}, f, indent=2)
        vis_path = os.path.join(out_dir, "comparison_overlay.png")
        detector.save_visualization(
            real_p, cad_p, results, summary, clean_masks,
            vis_path,
            title_prefix=f"{title} — ",
        )
        overlay_paths.append(vis_path)
        dt = time.perf_counter() - t0
        absent = [r.name for r in results if r.status == "ABSENT"]
        all_summaries[slug] = {"summary": summary, "absent_parts": absent, "runtime_sec": round(dt, 2)}
        print(f"[{slug}] ({dt:.2f}s) Present={summary['present_count']} | Absent={summary['absent_count']} -> {absent}")

    with open(os.path.join("outputs", "all_summaries.json"), "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)

    final_png = os.path.join("outputs", "final_output_results.png")
    final_jpg = os.path.join("outputs", "final_output_results.jpg")
    combine_overlays(overlay_paths, final_png, all_summaries=all_summaries, out_jpg=final_jpg)
    print(f"\nSaved final output images -> {final_png} & {final_jpg}")
    print("Saved all outputs to outputs/")


if __name__ == "__main__":
    main()
