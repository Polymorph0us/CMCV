"""Dataset loaders and wired runners for Public Benchmark Regimes R1-R4 (Section 5)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from benchmarks.metrics import history_induced_drift_rate, summarize_claim_metrics
from cmcv.config import load_config
from cmcv.generator import BaseGenerator, Qwen25VLGenerator, ReplayGenerator
from cmcv.pipeline import CMCVPipeline
from cmcv.retriever import BaseRetriever, ColPaliRetriever, LocalPatchRetriever
from cmcv.schemas import PageEvidence, Verdict


def _load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "data" in data:
        return list(data["data"])
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported dataset JSON layout in {path}")


def _build_runtime_components(
    use_gpu: bool = False,
    ablation_name: str | None = None,
) -> tuple[BaseRetriever, BaseGenerator | None, dict[str, Any]]:
    cfg = load_config(ablation_name=ablation_name)
    if use_gpu:
        cfg["verifiers"]["backend"] = "gpu"
        retriever: BaseRetriever = ColPaliRetriever()
        generator: BaseGenerator | None = Qwen25VLGenerator()
    else:
        retriever = LocalPatchRetriever()
        generator = None
    return retriever, generator, cfg


def run_r1_pope_chair(
    data_dir: Path,
    use_gpu: bool = False,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Regime R1: Object & attribute hallucination evaluation (POPE / CHAIR)."""
    manifest = data_dir / "pope.jsonl"
    if not manifest.exists():
        manifest = data_dir / "pope.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Expected pope.jsonl or pope.json in {data_dir}")

    records = _load_records(manifest)[:max_samples]
    retriever, generator, cfg = _build_runtime_components(use_gpu=use_gpu)
    preds: list[Verdict] = []
    golds: list[Verdict] = []
    confs: list[float] = []

    for idx, rec in enumerate(records, start=1):
        img_path = data_dir / str(rec["image"])
        page = PageEvidence(
            page_id=str(rec.get("id", idx)),
            page_idx=1,
            image_path=str(img_path),
            metadata={"gt_detections": rec.get("detections", [])},
        )
        pipe = CMCVPipeline(config=cfg, retriever=retriever, generator=generator)
        draft = rec.get("draft_response")
        if draft is None and generator is None:
            draft = f"There is a {rec.get('object', 'object')} on page 1."
        turn = pipe.run_turn(query=str(rec.get("question", "")), evidence_pages=[page], draft_response=draft)
        if turn.verification_results:
            vr = turn.verification_results[0]
            preds.append(vr.verdict)
            confs.append(max(vr.s_plus, vr.s_minus))
        else:
            preds.append(Verdict.UNVERIFIABLE)
            confs.append(0.0)
        label_str = str(rec.get("label", "yes")).lower()
        golds.append(Verdict.SUPPORTED if label_str in {"yes", "supported", "true", "1"} else Verdict.CONTRADICTED)

    metrics = summarize_claim_metrics(preds, golds, confidences=confs)
    return {"regime": "R1_POPE_CHAIR", "n_samples": len(records), "metrics": metrics}


def run_r2_hallusionbench(
    data_dir: Path,
    use_gpu: bool = False,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Regime R2: Spatial, count, and subtle edit verification (HallusionBench)."""
    manifest = data_dir / "hallusion_bench.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Expected hallusion_bench.json in {data_dir}")
    records = _load_records(manifest)[:max_samples]
    retriever, generator, cfg = _build_runtime_components(use_gpu=use_gpu)
    preds: list[Verdict] = []
    golds: list[Verdict] = []
    confs: list[float] = []

    for idx, rec in enumerate(records, start=1):
        img_path = data_dir / str(rec["filename"])
        page = PageEvidence(
            page_id=str(rec.get("id", idx)),
            page_idx=1,
            image_path=str(img_path),
            metadata={"gt_detections": rec.get("detections", [])},
        )
        pipe = CMCVPipeline(config=cfg, retriever=retriever, generator=generator)
        draft = str(rec.get("draft_response") or rec.get("question", ""))
        turn = pipe.run_turn(query=str(rec.get("question", "")), evidence_pages=[page], draft_response=draft)
        if turn.verification_results:
            vr = turn.verification_results[0]
            preds.append(vr.verdict)
            confs.append(max(vr.s_plus, vr.s_minus))
        else:
            preds.append(Verdict.UNVERIFIABLE)
            confs.append(0.0)
        golds.append(Verdict(rec.get("gold_verdict", Verdict.SUPPORTED.value)))

    return {
        "regime": "R2_HallusionBench",
        "n_samples": len(records),
        "metrics": summarize_claim_metrics(preds, golds, confidences=confs),
    }


def run_r3_docvqa_multipage(
    data_dir: Path,
    k_values: tuple[int, ...] = (1, 3, 6, 10),
    gold_removed: bool = False,
    use_gpu: bool = False,
    seed: int = 42,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Regime R3: DocVQA/InfographicVQA with hard-negative distractors k in {1,3,6,10} & gold-removed."""
    manifest = data_dir / "docvqa.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Expected docvqa.json in {data_dir}")
    records = _load_records(manifest)[:max_samples]
    rng = random.Random(seed)
    retriever, generator, cfg = _build_runtime_components(use_gpu=use_gpu)

    all_pages = [
        PageEvidence(
            page_id=str(rec.get("id", i)),
            page_idx=1,
            image_path=str(data_dir / str(rec["image"])),
            text_hint=str(rec.get("title", "")),
        )
        for i, rec in enumerate(records, start=1)
    ]

    by_k: dict[int, dict[str, Any]] = {}
    for k in k_values:
        preds: list[Verdict] = []
        golds: list[Verdict] = []
        for idx, rec in enumerate(records):
            gold_page = all_pages[idx].model_copy(update={"page_idx": 1})
            distractor_pool = [p for j, p in enumerate(all_pages) if j != idx]
            rng.shuffle(distractor_pool)
            if gold_removed:
                pool = [p.model_copy(update={"page_idx": p_i}) for p_i, p in enumerate(distractor_pool[:k], start=1)]
                gold_v = Verdict.UNVERIFIABLE
            else:
                chosen = [gold_page] + distractor_pool[: max(0, k - 1)]
                pool = [p.model_copy(update={"page_idx": p_i}) for p_i, p in enumerate(chosen, start=1)]
                gold_v = Verdict(rec.get("gold_verdict", Verdict.SUPPORTED.value))

            pipe = CMCVPipeline(config=cfg, retriever=retriever, generator=generator)
            draft = str(rec.get("draft_response") or f"The total value is {rec.get('answer', '')}.")
            turn = pipe.run_turn(query=str(rec.get("question", "")), evidence_pages=pool, draft_response=draft)
            preds.append(turn.verification_results[0].verdict if turn.verification_results else Verdict.UNVERIFIABLE)
            golds.append(gold_v)
        by_k[k] = summarize_claim_metrics(preds, golds)

    return {"regime": "R3_DocVQA_Multipage", "gold_removed": gold_removed, "by_k": by_k}


def run_r4_multiturn_dialogue(
    data_dir: Path,
    use_gpu: bool = False,
    ablation_name: str | None = None,
) -> dict[str, Any]:
    """Regime R4: Multi-turn (3-5 turns) visual dialogues measuring History-Induced Drift DR (Eq. 10)."""
    manifest = data_dir / "dialogues_r4.json"
    if not manifest.exists():
        raise FileNotFoundError(f"Expected dialogues_r4.json in {data_dir}")
    dialogues = _load_records(manifest)
    retriever, generator, cfg = _build_runtime_components(use_gpu=use_gpu, ablation_name=ablation_name)

    sys_errors: list[list[int]] = []
    oracle_errors: list[list[int]] = []

    for dlg in dialogues:
        pages = [
            PageEvidence(
                page_id=str(p.get("id", idx)),
                page_idx=idx,
                image_path=str(data_dir / str(p["image"])),
                text_hint=str(p.get("hint", "")),
            )
            for idx, p in enumerate(dlg["pages"], start=1)
        ]
        gen = generator or ReplayGenerator(responses=[t["draft"] for t in dlg["turns"]])
        pipe = CMCVPipeline(config=cfg, ablation_name=ablation_name, retriever=retriever, generator=gen)
        pipe.index_pages(pages)

        s_errs: list[int] = []
        o_errs: list[int] = []
        for turn_spec in dlg["turns"]:
            res = pipe.run_turn(query=str(turn_spec["query"]), evidence_pages=pages)
            bad_phrases = [str(bp).lower() for bp in turn_spec.get("forbidden_phrases", [])]
            err_cnt = sum(1 for bp in bad_phrases if bp in res.mitigated_response.lower())
            s_errs.append(err_cnt)
            o_errs.append(int(turn_spec.get("oracle_error_count", 0)))
        sys_errors.append(s_errs)
        oracle_errors.append(o_errs)

    dr = history_induced_drift_rate(sys_errors, oracle_errors)
    return {
        "regime": "R4_Multiturn_Dialogue",
        "ablation": ablation_name or "full_cmcv",
        "n_dialogues": len(dialogues),
        "history_induced_drift_rate": dr,
    }


def run_public_regime(regime: str, data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Dispatch CLI `cmcv bench --mode r1|r2|r3|r4`."""
    r = regime.lower().strip()
    if r == "r1":
        res = run_r1_pope_chair(data_dir)
    elif r == "r2":
        res = run_r2_hallusionbench(data_dir)
    elif r == "r3":
        res = run_r3_docvqa_multipage(data_dir)
    elif r == "r4":
        res = run_r4_multiturn_dialogue(data_dir)
    else:
        raise ValueError(f"Unknown public regime '{regime}'. Expected r1, r2, r3, or r4.")
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / f"{r}_results.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
