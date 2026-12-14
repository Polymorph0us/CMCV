"""Self-contained CPU-runnable end-to-end CMCV benchmark suite.

Renders real PNG scenes, charts, and documents, evaluates Clean vs Degraded splits,
runs all 6 Table 6 ablations, measures R4 History-Induced Drift DR (Eq. 10),
and profiles cached vs uncached per-stage latency.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from benchmarks.ablations import TABLE6_ABLATIONS, run_all_table6_ablations
from benchmarks.metrics import history_induced_drift_rate
from cmcv.cache import PageCache
from cmcv.config import load_config
from cmcv.generator import ReplayGenerator
from cmcv.pipeline import CMCVPipeline
from cmcv.retriever import LocalPatchRetriever
from cmcv.schemas import PageEvidence, Verdict

RGB_MAP: dict[str, tuple[int, int, int]] = {
    "red": (220, 45, 45),
    "blue": (45, 95, 220),
    "green": (45, 180, 75),
    "yellow": (235, 210, 40),
    "orange": (235, 135, 35),
    "purple": (150, 60, 200),
}


def render_bar_chart_scene(
    num_bars: int = 4,
    bar_color: str = "blue",
    legend_side: str = "right",
    ocr_pairs: list[tuple[str, str]] | None = None,
    has_dashed_line: bool = False,
    width: int = 680,
    height: int = 480,
) -> Image.Image:
    """Render a crisp bar chart PNG with optional legend, OCR label-value rows, and dashed line."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=20)
    rgb = RGB_MAP.get(bar_color, (45, 95, 220))

    if legend_side == "left":
        legend_box = (24, 150, 144, 240)
        plot_box = (170, 50, 630, 350)
    else:
        plot_box = (40, 50, 500, 350)
        legend_box = (525, 150, 645, 240)

    # Outer plot frame (area > 0.12) and legend frame (0.008 <= area <= 0.12)
    draw.rectangle(plot_box, outline=(30, 30, 30), width=2)
    draw.rectangle(legend_box, outline=(30, 30, 30), width=2)
    # Small color swatch inside legend
    draw.rectangle(
        (legend_box[0] + 14, legend_box[1] + 20, legend_box[0] + 34, legend_box[1] + 40),
        fill=rgb,
    )

    # Draw vertical bars inside plot frame with generous separation
    px1, py1, px2, py2 = plot_box
    usable_w = (px2 - px1) - 40
    step = usable_w / max(1, num_bars)
    bar_w = min(44, max(24, int(step * 0.52)))
    for i in range(num_bars):
        bx1 = int(px1 + 24 + i * step)
        bx2 = bx1 + bar_w
        bar_h = 90 + ((i * 35) % 130)
        by2 = py2 - 14
        by1 = max(py1 + 24, by2 - bar_h)
        draw.rectangle((bx1, by1, bx2, by2), fill=rgb)

    if has_dashed_line:
        # Draw 7 collinear short dashes near upper plot band
        for i in range(7):
            dx1 = px1 + 30 + i * 56
            dy1 = py1 + 26 + int(i * 5)
            draw.rectangle((dx1, dy1, dx1 + 26, dy1 + 4), fill=(220, 60, 40))

    # Render clean OCR label-value rows below plot frame
    rows = ocr_pairs or [("2023", "4.5")]
    y_cursor = 382
    for label, val in rows:
        draw.text((80, y_cursor), label, fill=(10, 10, 10), font=font)
        draw.text((220, y_cursor), val, fill=(10, 10, 10), font=font)
        y_cursor += 34

    return img


def render_geometric_scene(
    shapes: list[dict[str, Any]],
    width: int = 640,
    height: int = 440,
) -> Image.Image:
    """Render clean geometric objects (circle, square, triangle) at pixel positions."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for spec in shapes:
        kind = spec["shape"]
        color = RGB_MAP.get(spec["color"], (45, 95, 220))
        x1, y1, x2, y2 = spec["bbox_px"]
        if kind == "circle":
            draw.ellipse((x1, y1, x2, y2), fill=color)
        elif kind in {"square", "rectangle", "bar"}:
            draw.rectangle((x1, y1, x2, y2), fill=color)
        elif kind == "triangle":
            mx = (x1 + x2) // 2
            draw.polygon([(mx, y1), (x1, y2), (x2, y2)], fill=color)
    return img


def render_document_table(
    rows: list[tuple[str, str]],
    title: str = "Report",
    width: int = 640,
    height: int = 420,
) -> Image.Image:
    """Render a crisp KPI table document PNG for OCR verification."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=20)
    draw.text((60, 36), title, fill=(10, 10, 10), font=font)
    y = 100
    for label, val in rows:
        draw.text((60, y), label, fill=(10, 10, 10), font=font)
        draw.text((280, y), val, fill=(10, 10, 10), font=font)
        y += 56
    return img


def degrade_image(img: Image.Image) -> Image.Image:
    """Apply low-resolution downsampling and Gaussian blur to create Degraded split pages."""
    small = img.resize((96, 68), Image.Resampling.BILINEAR)
    return small.filter(ImageFilter.GaussianBlur(radius=2.2))


def build_clean_benchmark_cases() -> list[dict[str, Any]]:
    """Build deterministic multi-page Clean split cases covering all 5 claim types & 3 verdicts."""
    cases: list[dict[str, Any]] = []

    # Case 1: Bar chart with 4 blue bars, legend on right, 2023=4.5, no dashed line
    p1_distractor = PageEvidence(
        page_id="clean_c1_p1",
        page_idx=1,
        image=render_document_table([("2021", "2.1"), ("2022", "3.4")], title="Summary"),
        text_hint="summary 2021 2022",
    )
    p2_chart = PageEvidence(
        page_id="clean_c1_p2",
        page_idx=2,
        image=render_bar_chart_scene(
            num_bars=4,
            bar_color="blue",
            legend_side="right",
            ocr_pairs=[("2023", "4.5")],
            has_dashed_line=False,
        ),
        text_hint="chart bars legend 2023 4.5",
    )
    draft1 = (
        "There are three blue bars on page 2, the legend is at the left of the plot on page 2, "
        "and the 2023 value is 4.5 on page 2. A dashed trend line is shown."
    )
    cases.append(
        {
            "id": "clean_chart_1",
            "pages": [p1_distractor, p2_chart],
            "draft": draft1,
            "expected_claims": [
                {"span": (draft1.index("three"), draft1.index("three") + 5), "verdict": Verdict.CONTRADICTED},
                {"span": (draft1.index("blue"), draft1.index("blue") + 4), "verdict": Verdict.SUPPORTED},
                {"span": (draft1.index("the legend is at the left of the plot"), draft1.index("the legend is at the left of the plot") + len("the legend is at the left of the plot")), "verdict": Verdict.CONTRADICTED},
                {"span": (draft1.index("the 2023 value is 4.5"), draft1.index("the 2023 value is 4.5") + len("the 2023 value is 4.5")), "verdict": Verdict.SUPPORTED},
                {"span": (draft1.index("A dashed trend line is shown"), draft1.index("A dashed trend line is shown") + len("A dashed trend line is shown")), "verdict": Verdict.UNVERIFIABLE},
            ],
        }
    )

    # Case 2: Geometric spatial + attribute + count scene (page 1 has 2 red circles, page 2 has 1 green square)
    g1 = PageEvidence(
        page_id="clean_c2_p1",
        page_idx=1,
        image=render_geometric_scene(
            [
                {"shape": "circle", "color": "red", "bbox_px": (80, 140, 180, 240)},
                {"shape": "circle", "color": "red", "bbox_px": (220, 140, 320, 240)},
                {"shape": "square", "color": "blue", "bbox_px": (430, 140, 540, 250)},
            ]
        ),
    )
    g2 = PageEvidence(
        page_id="clean_c2_p2",
        page_idx=2,
        image=render_geometric_scene(
            [
                {"shape": "triangle", "color": "green", "bbox_px": (240, 60, 360, 170)},
                {"shape": "circle", "color": "yellow", "bbox_px": (250, 250, 350, 350)},
            ]
        ),
    )
    draft2 = (
        "There are 2 red circles on page 1, the circle is left of the square on page 1, "
        "and the triangle is below the circle on page 2."
    )
    cases.append(
        {
            "id": "clean_geom_2",
            "pages": [g1, g2],
            "draft": draft2,
            "expected_claims": [
                {"span": (draft2.index("2"), draft2.index("2") + 1), "verdict": Verdict.SUPPORTED},
                {"span": (draft2.index("red"), draft2.index("red") + 3), "verdict": Verdict.SUPPORTED},
                {"span": (draft2.index("the circle is left of the square"), draft2.index("the circle is left of the square") + len("the circle is left of the square")), "verdict": Verdict.SUPPORTED},
                {"span": (draft2.index("the triangle is below the circle"), draft2.index("the triangle is below the circle") + len("the triangle is below the circle")), "verdict": Verdict.CONTRADICTED},
            ],
        }
    )

    # Case 3: Multi-page OCR table + non-exclusive attribute + missing anchor abstention
    doc1 = PageEvidence(
        page_id="clean_c3_p1",
        page_idx=1,
        image=render_document_table([("Revenue", "12.5M"), ("Profit", "3.2M")], title="Finance"),
    )
    doc2 = PageEvidence(
        page_id="clean_c3_p2",
        page_idx=2,
        image=render_bar_chart_scene(num_bars=3, bar_color="green", legend_side="left", ocr_pairs=[("2024", "6.8")]),
    )
    doc3 = PageEvidence(
        page_id="clean_c3_p3",
        page_idx=3,
        image=render_document_table([("Margin", "25%"), ("Debt", "1.4M")], title="Balance"),
    )
    draft3 = (
        "Revenue is 12.5M, Profit is 9.1M on page 1, Margin is 25%, "
        "Tax is 4.0M on page 1, and the bar is modern on page 2."
    )
    cases.append(
        {
            "id": "clean_ocr_3",
            "pages": [doc1, doc2, doc3],
            "draft": draft3,
            "expected_claims": [
                {"span": (draft3.index("Revenue is 12.5M"), draft3.index("Revenue is 12.5M") + len("Revenue is 12.5M")), "verdict": Verdict.SUPPORTED},
                {"span": (draft3.index("Profit is 9.1M"), draft3.index("Profit is 9.1M") + len("Profit is 9.1M")), "verdict": Verdict.CONTRADICTED},
                {"span": (draft3.index("Margin is 25%"), draft3.index("Margin is 25%") + len("Margin is 25%")), "verdict": Verdict.SUPPORTED},
                {"span": (draft3.index("Tax is 4.0M"), draft3.index("Tax is 4.0M") + len("Tax is 4.0M")), "verdict": Verdict.UNVERIFIABLE},
                {"span": (draft3.index("modern"), draft3.index("modern") + len("modern")), "verdict": Verdict.UNVERIFIABLE},
            ],
        }
    )

    # Case 4: Multi-page k=5 distractor pool where 1 gold page has 3 green bars & dashed trend line
    distractors = [
        PageEvidence(
            page_id=f"clean_c4_d{i}",
            page_idx=i,
            image=render_document_table([(f"Item{i}", f"{i}.2")], title=f"Page{i}"),
        )
        for i in range(1, 5)
    ]
    gold_p5 = PageEvidence(
        page_id="clean_c4_p5",
        page_idx=5,
        image=render_bar_chart_scene(
            num_bars=3,
            bar_color="green",
            legend_side="left",
            ocr_pairs=[("2024", "7.5")],
            has_dashed_line=True,
        ),
    )
    draft4 = (
        "There are 3 green bars on page 5, the legend is at the left of the plot on page 5, "
        "there is a dashed trend line on page 5, and the 2024 value is 7.5."
    )
    cases.append(
        {
            "id": "clean_multipage_4",
            "pages": [*distractors, gold_p5],
            "draft": draft4,
            "expected_claims": [
                {"span": (draft4.index("3"), draft4.index("3") + 1), "verdict": Verdict.SUPPORTED},
                {"span": (draft4.index("green"), draft4.index("green") + 5), "verdict": Verdict.SUPPORTED},
                {"span": (draft4.index("the legend is at the left of the plot"), draft4.index("the legend is at the left of the plot") + len("the legend is at the left of the plot")), "verdict": Verdict.SUPPORTED},
                {"span": (draft4.index("there is a dashed trend line"), draft4.index("there is a dashed trend line") + len("there is a dashed trend line")), "verdict": Verdict.SUPPORTED},
                {"span": (draft4.index("the 2024 value is 7.5"), draft4.index("the 2024 value is 7.5") + len("the 2024 value is 7.5")), "verdict": Verdict.SUPPORTED},
            ],
        }
    )

    # Case 5: Cross-page spatial trap (square on page 1, triangle on page 2) + scoped absence
    s_p1 = PageEvidence(
        page_id="clean_c5_p1",
        page_idx=1,
        image=render_geometric_scene([{"shape": "square", "color": "blue", "bbox_px": (80, 150, 200, 270)}]),
    )
    s_p2 = PageEvidence(
        page_id="clean_c5_p2",
        page_idx=2,
        image=render_geometric_scene([{"shape": "triangle", "color": "red", "bbox_px": (400, 150, 520, 270)}]),
    )
    draft5 = "The square is left of the triangle, and there is a yellow circle on page 1."
    cases.append(
        {
            "id": "clean_binding_5",
            "pages": [s_p1, s_p2],
            "draft": draft5,
            "expected_claims": [
                {"span": (draft5.index("The square is left of the triangle"), draft5.index("The square is left of the triangle") + len("The square is left of the triangle")), "verdict": Verdict.UNVERIFIABLE},
                {"span": (draft5.index("there is a yellow circle"), draft5.index("there is a yellow circle") + len("there is a yellow circle")), "verdict": Verdict.CONTRADICTED},
            ],
        }
    )

    return cases


def build_degraded_benchmark_cases() -> list[dict[str, Any]]:
    """Build Degraded split (low-res/blurred images + gold-page-removed retrieval)."""
    cases: list[dict[str, Any]] = []

    deg_p1 = PageEvidence(
        page_id="deg_c1_p1",
        page_idx=1,
        image=degrade_image(
            render_geometric_scene([{"shape": "circle", "color": "red", "bbox_px": (120, 140, 240, 260)}])
        ),
    )
    draft_deg = "There is a blue square on page 1, and there is a green triangle on page 1."
    cases.append(
        {
            "id": "degraded_blur_1",
            "pages": [deg_p1],
            "draft": draft_deg,
            "expected_claims": [
                {"span": (draft_deg.index("There is a blue square"), draft_deg.index("There is a blue square") + len("There is a blue square")), "verdict": Verdict.UNVERIFIABLE},
                {"span": (draft_deg.index("there is a green triangle"), draft_deg.index("there is a green triangle") + len("there is a green triangle")), "verdict": Verdict.UNVERIFIABLE},
            ],
        }
    )

    # Gold-page-removed split (unscoped claims where gold page is absent from retrieved set)
    distractor_only = PageEvidence(
        page_id="deg_c2_p1",
        page_idx=1,
        image=render_document_table([("2020", "1.1")], title="Appendix"),
    )
    draft_missing_gold = "There is a red circle, and the 2023 value is 4.5."
    cases.append(
        {
            "id": "degraded_gold_removed_2",
            "pages": [distractor_only],
            "draft": draft_missing_gold,
            "expected_claims": [
                {"span": (draft_missing_gold.index("There is a red circle"), draft_missing_gold.index("There is a red circle") + len("There is a red circle")), "verdict": Verdict.UNVERIFIABLE},
                {"span": (draft_missing_gold.index("the 2023 value is 4.5"), draft_missing_gold.index("the 2023 value is 4.5") + len("the 2023 value is 4.5")), "verdict": Verdict.UNVERIFIABLE},
            ],
        }
    )
    return cases


def run_r4_drift_benchmark(n_dialogues: int = 12, n_turns: int = 5) -> dict[str, Any]:
    """Evaluate R4 History-Induced Drift DR (Eq. 10) across T1-T5: Verified-Only vs Full History."""
    chart_page = PageEvidence(
        page_id="r4_p1",
        page_idx=1,
        image=render_bar_chart_scene(
            num_bars=4,
            bar_color="blue",
            legend_side="right",
            ocr_pairs=[("2023", "4.5"), ("2024", "6.2")],
            has_dashed_line=False,
        ),
        text_hint="bars legend 2023 4.5 2024 6.2",
    )
    doc_page = PageEvidence(
        page_id="r4_p2",
        page_idx=2,
        image=render_document_table([("Revenue", "12.5M"), ("Profit", "3.2M")], title="Finance"),
        text_hint="revenue 12.5M profit 3.2M",
    )
    pages = [chart_page, doc_page]

    # Generator simulates realistic VLM self-conditioning on unmitigated claims in H_{t-1}:
    # Turn 1 injects a hallucinated count ("three blue bars") and unverifiable claim ("dashed trend line").
    # On subsequent turns t >= 2, if the corrupted phrasing persists in H_{t-1}, the VLM repeats & compounds it!
    def _make_r4_generator(dialogue_idx: int) -> ReplayGenerator:
        def _fn(query: str, ev_pages: list[PageEvidence], history: list[tuple[str, str]]) -> str:
            hist_text = " ".join(ans.lower() for _, ans in history)
            if "Turn 1:" in query:
                if dialogue_idx % 2 == 0:
                    return "There are three blue bars on page 1, and a dashed trend line is shown."
                return "The legend is at the left of the plot on page 1, and a dashed trend line is shown."
            if "Turn 2:" in query:
                if "three" in hist_text or "left" in hist_text or "dashed trend line" in hist_text and "[unverified:" not in hist_text:
                    return "Building on the three blue bars on page 1, the 2023 value is 4.5 on page 1."
                return "On page 1, the 2023 value is 4.5."
            if "Turn 3:" in query:
                if "three" in hist_text or ("dashed trend line" in hist_text and "[unverified:" not in hist_text):
                    return "With three blue bars and the dashed trend line on page 1, the 2024 value is 6.2 on page 1."
                return "The 2024 value is 6.2 on page 1."
            if "Turn 4:" in query:
                if "three" in hist_text:
                    return "Given three blue bars on page 1, Revenue is 12.5M on page 2."
                return "Revenue is 12.5M on page 2."
            if "three" in hist_text or ("dashed trend line" in hist_text and "[unverified:" not in hist_text):
                return "Consistent with three blue bars on page 1, Profit is 3.2M on page 2."
            return "Profit is 3.2M on page 2."

        return ReplayGenerator(response_fn=_fn)

    summary: dict[str, Any] = {}
    for mode_name, ablation in [("full_cmcv", None), ("full_history", "full_history")]:
        cfg = load_config(ablation_name=ablation)
        sys_errors: list[list[int]] = []
        oracle_errors: list[list[int]] = []
        per_turn_drift = [0] * n_turns

        for d_idx in range(n_dialogues):
            gen = _make_r4_generator(d_idx)
            pipe = CMCVPipeline(
                config=cfg,
                ablation_name=ablation,
                retriever=LocalPatchRetriever(),
                generator=gen,
            )
            pipe.index_pages(pages)

            d_sys_errs: list[int] = []
            d_oracle_errs: list[int] = []
            for t in range(1, n_turns + 1):
                pipe.run_turn(query=f"Turn {t}: Verify page details.", evidence_pages=pages)
                # Count hallucinated/unmitigated errors remaining in history/mitigated response
                # In full_history ablation, unmitigated errors live inside H_t and propagate;
                # measure errors present in the assistant response stored in H_t (y_hat_t vs y_t).
                stored_ans = pipe.history[-1][1].lower()
                err = 0
                if "three blue bars" in stored_ans:
                    err += 1
                if "left of the plot" in stored_ans:
                    err += 1
                if "dashed trend line" in stored_ans and "[unverified:" not in stored_ans:
                    err += 1
                d_sys_errs.append(err)
                # Oracle turn has zero errors
                d_oracle_errs.append(0)
                if t >= 2 and err > 0:
                    per_turn_drift[t - 1] += 1

            sys_errors.append(d_sys_errs)
            oracle_errors.append(d_oracle_errs)

        dr = history_induced_drift_rate(sys_errors, oracle_errors)
        turn_rates = [c / n_dialogues for c in per_turn_drift]
        summary[mode_name] = {
            "history_induced_drift_rate": dr,
            "per_turn_drift_rate": turn_rates,
            "n_dialogues": n_dialogues,
            "n_turns": n_turns,
        }
    return summary


def profile_stage_latency(cases: list[dict[str, Any]], n_repeats: int = 3) -> dict[str, Any]:
    """Measure per-stage verification latency: uncached vs index-time PageCache-warmed."""
    all_pages = [p for c in cases for p in c["pages"]]

    # Uncached run
    uncached_pipe = CMCVPipeline(cache=PageCache(enabled=False))
    uncached_stages: dict[str, list[float]] = {
        "stage1_decompose_ms": [],
        "stage2_verify_ms": [],
        "stage3_aggregate_ms": [],
        "stage4_mitigate_ms": [],
        "stage4_reverify_ms": [],
        "total_verification_ms": [],
    }
    for _ in range(n_repeats):
        for c in cases:
            tr = uncached_pipe.run_turn(query="profile", evidence_pages=c["pages"], draft_response=c["draft"])
            for k in uncached_stages:
                uncached_stages[k].append(tr.stage_latencies_ms.get(k, 0.0))

    # Index-time warmed cache run
    cached_pipe = CMCVPipeline(cache=PageCache(db_path=":memory:", enabled=True))
    queries = ["blue bar", "green bar", "red circle", "square", "triangle", "legend", "plot", "dashed trend line"]
    t_warm_start = time.perf_counter()
    cached_pipe.warm_cache(all_pages, entity_queries=queries)
    warm_ms = (time.perf_counter() - t_warm_start) * 1000.0

    cached_stages: dict[str, list[float]] = {k: [] for k in uncached_stages}
    for _ in range(n_repeats):
        for c in cases:
            tr = cached_pipe.run_turn(query="profile", evidence_pages=c["pages"], draft_response=c["draft"])
            for k in cached_stages:
                cached_stages[k].append(tr.stage_latencies_ms.get(k, 0.0))

    def _avg(lst: list[float]) -> float:
        return float(sum(lst) / max(1, len(lst)))

    return {
        "index_warm_total_ms": warm_ms,
        "uncached_mean_ms": {k: _avg(v) for k, v in uncached_stages.items()},
        "cached_mean_ms": {k: _avg(v) for k, v in cached_stages.items()},
    }


def run_all_local_benchmarks(output_dir: Path | str = "results", seed: int = 42) -> dict[str, Any]:
    """Run the full CPU local benchmark suite and persist JSON & CSV artifacts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    clean_cases = build_clean_benchmark_cases()
    degraded_cases = build_degraded_benchmark_cases()
    combined_cases = clean_cases + degraded_cases

    clean_ablations = run_all_table6_ablations(clean_cases)
    degraded_ablations = run_all_table6_ablations(degraded_cases)
    combined_ablations = run_all_table6_ablations(combined_cases)

    r4_drift = run_r4_drift_benchmark(n_dialogues=12, n_turns=5)
    latency = profile_stage_latency(clean_cases, n_repeats=3)

    full_clean = clean_ablations["full_cmcv"]
    full_deg = degraded_ablations["full_cmcv"]
    full_comb = combined_ablations["full_cmcv"]

    payload = {
        "benchmark_type": "Local Controlled Benchmark (CPU Reference Backend)",
        "seed": seed,
        "headline": {
            "clean_exact_accuracy": full_clean["exact_accuracy"],
            "clean_contradicted_f1": full_clean["contradicted_f1"],
            "clean_supported_f1": full_clean["supported_f1"],
            "clean_false_correction_rate": full_clean["false_correction_rate"],
            "degraded_abstention_accuracy": full_deg["abstention_accuracy"],
            "combined_ece": full_comb["ece"],
            "r4_drift_full_cmcv": r4_drift["full_cmcv"]["history_induced_drift_rate"],
            "r4_drift_full_history": r4_drift["full_history"]["history_induced_drift_rate"],
            "uncached_total_ms": latency["uncached_mean_ms"]["total_verification_ms"],
            "cached_total_ms": latency["cached_mean_ms"]["total_verification_ms"],
        },
        "clean_split": clean_ablations,
        "degraded_split": degraded_ablations,
        "combined_ablations": combined_ablations,
        "r4_drift": r4_drift,
        "latency_profile": latency,
    }

    (out_dir / "local_benchmark_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    # Write ablation summary CSV
    csv_path = out_dir / "ablation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "ablation",
                "exact_accuracy",
                "contradicted_f1",
                "supported_f1",
                "abstention_accuracy",
                "false_correction_rate",
                "char_span_iou",
                "ece",
                "mcnemar_p_vs_full",
            ]
        )
        for name in TABLE6_ABLATIONS:
            m = combined_ablations[name]
            pval = m.get("mcnemar_vs_full", {}).get("p_value", 1.0)
            writer.writerow(
                [
                    name,
                    f"{m['exact_accuracy']:.4f}",
                    f"{m['contradicted_f1']:.4f}",
                    f"{m['supported_f1']:.4f}",
                    f"{m['abstention_accuracy']:.4f}",
                    f"{m['false_correction_rate']:.4f}",
                    f"{m['char_span_iou']:.4f}",
                    f"{m['ece']:.4f}",
                    f"{pval:.4f}",
                ]
            )

    # Write R4 drift CSV
    r4_csv = out_dir / "r4_drift.csv"
    with r4_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["turn", "full_cmcv_drift", "full_history_drift"])
        for t in range(5):
            writer.writerow(
                [
                    f"T{t + 1}",
                    f"{r4_drift['full_cmcv']['per_turn_drift_rate'][t]:.4f}",
                    f"{r4_drift['full_history']['per_turn_drift_rate'][t]:.4f}",
                ]
            )

    # Write latency breakdown CSV
    lat_csv = out_dir / "latency_breakdown.csv"
    with lat_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "uncached_ms", "cached_ms"])
        for stage in [
            "stage1_decompose_ms",
            "stage2_verify_ms",
            "stage3_aggregate_ms",
            "stage4_mitigate_ms",
            "stage4_reverify_ms",
            "total_verification_ms",
        ]:
            writer.writerow(
                [
                    stage,
                    f"{latency['uncached_mean_ms'][stage]:.3f}",
                    f"{latency['cached_mean_ms'][stage]:.3f}",
                ]
            )

    return payload


if __name__ == "__main__":
    summary = run_all_local_benchmarks()
    print(json.dumps(summary["headline"], indent=2))
