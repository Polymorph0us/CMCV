"""Command-line interface for CMCV (`cmcv verify`, `cmcv calibrate`, `cmcv bench`, `cmcv plot`)."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from cmcv.calibration import PerTypeCalibrator
from cmcv.config import load_config
from cmcv.pipeline import CMCVPipeline
from cmcv.schemas import ClaimType, PageEvidence

app = typer.Typer(
    name="cmcv",
    help="Cross-Modal Consistency Verification (CMCV) CLI for Vision RAG.",
    add_completion=False,
)


@app.command()
def verify(
    image: list[Path] = typer.Option(..., "--image", "-i", help="Path(s) to retrieved page images (1-indexed order)."),
    draft: str = typer.Option(..., "--draft", "-d", help="Draft VLM response y_t to verify and mitigate."),
    query: str = typer.Option("Verify the visual claims.", "--query", "-q", help="User query q_t."),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config."),
    ablation: str | None = typer.Option(None, "--ablation", help="Optional Table 6 ablation preset."),
    json_out: bool = typer.Option(False, "--json", help="Emit full TurnResult JSON."),
) -> None:
    """Verify a draft response against one or more page images and emit the mitigated output."""
    pages = [
        PageEvidence(page_id=p.stem, page_idx=idx, image_path=str(p))
        for idx, p in enumerate(image, start=1)
    ]
    cfg = load_config(config_path=config, ablation_name=ablation)
    pipe = CMCVPipeline(config=cfg, ablation_name=ablation)
    result = pipe.run_turn(query=query, evidence_pages=pages, draft_response=draft)
    if json_out:
        typer.echo(result.model_dump_json(indent=2))
        return
    typer.echo(f"Draft:     {result.draft_response}")
    typer.echo(f"Mitigated: {result.mitigated_response}")
    typer.echo("\nClaims:")
    for vr in result.verification_results:
        typer.echo(
            f"  - [{vr.claim.claim_type.value}] '{vr.claim.quote}' -> {vr.verdict.value} "
            f"(S+={vr.s_plus:.3f}, S-={vr.s_minus:.3f}, tag={vr.cause_tag.value}, page={vr.provenance.best_page_idx})"
        )


@app.command()
def calibrate(
    input_json: Path = typer.Option(..., "--input", "-i", help="JSON file with calibration samples per ClaimType."),
    output_json: Path = typer.Option(Path("results/calibration_report.json"), "--output", "-o"),
    method: str = typer.Option("temperature", "--method", help="temperature | isotonic"),
    epsilon: float = typer.Option(0.05, "--epsilon", help="Target FP rate epsilon for Wilson LCB."),
) -> None:
    """Fit per-type Temperature/Isotonic calibrators + Wilson LCB thresholds and report ECE."""
    data = json.loads(input_json.read_text(encoding="utf-8"))
    calibrator = PerTypeCalibrator(method=method)
    report: dict[str, dict[str, float]] = {}
    for type_key, payload in data.items():
        ctype = ClaimType(type_key)
        report[type_key] = calibrator.fit_type(
            ctype,
            raw_sigma_plus=payload["raw_sigma_plus"],
            pos_labels=payload["pos_labels"],
            raw_sigma_minus=payload["raw_sigma_minus"],
            neg_labels=payload["neg_labels"],
            target_epsilon=epsilon,
        )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    typer.echo(json.dumps(report, indent=2))


@app.command()
def bench(
    mode: str = typer.Option("local", "--mode", help="local | r1 | r2 | r3 | r4"),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Dataset root for public GPU benchmarks (R1-R4)."),
    out_dir: Path = typer.Option(Path("results"), "--out-dir"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Run local CPU benchmark suite or wired public R1-R4 benchmark runners."""
    if mode == "local":
        from benchmarks.run_local_benchmark import run_all_local_benchmarks

        summary = run_all_local_benchmarks(output_dir=out_dir, seed=seed)
        typer.echo(json.dumps(summary["headline"], indent=2))
        return

    from benchmarks.regimes import run_public_regime

    if data_dir is None:
        typer.echo("Error: --data-dir is required for public benchmark regimes (r1/r2/r3/r4).", err=True)
        raise typer.Exit(code=2)
    res = run_public_regime(regime=mode, data_dir=data_dir, output_dir=out_dir)
    typer.echo(json.dumps(res, indent=2))


@app.command()
def plot(
    results_dir: Path = typer.Option(Path("results"), "--results-dir"),
    assets_dir: Path = typer.Option(Path("assets"), "--assets-dir"),
) -> None:
    """Generate analytical paper Fig. 2(a,b,c) and benchmark PNG charts into `assets/`."""
    from scripts.generate_paper_figures import generate_all_figures

    paths = generate_all_figures(results_dir=results_dir, assets_dir=assets_dir)
    for p in paths:
        typer.echo(f"Generated: {p}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
