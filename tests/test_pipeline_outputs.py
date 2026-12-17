import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from eegfm_digest.config import Config
from eegfm_digest.llm import LLMRateLimitError
from eegfm_digest.pipeline import run_month


def _candidate(arxiv_id_base: str, published: str, title: str) -> dict:
    return {
        "arxiv_id": f"{arxiv_id_base}v1",
        "arxiv_id_base": arxiv_id_base,
        "version": 1,
        "title": title,
        "summary": f"{title} abstract",
        "authors": ["Author A"],
        "categories": ["cs.LG"],
        "published": published,
        "updated": published,
        "links": {
            "abs": f"https://arxiv.org/abs/{arxiv_id_base}",
            "pdf": f"https://arxiv.org/pdf/{arxiv_id_base}.pdf",
        },
    }


def _read_jsonl(path: Path) -> list[dict]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def test_pipeline_writes_backend_rows_and_skips_site(monkeypatch, tmp_path):
    candidates = [
        _candidate("2501.00002", "2025-01-03T00:00:00Z", "Rejected Paper"),
        _candidate("2501.00001", "2025-01-02T00:00:00Z", "Accepted Paper"),
    ]

    monkeypatch.setattr("eegfm_digest.pipeline.fetch_month_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr("eegfm_digest.pipeline.load_api_key", lambda *_args, **_kwargs: "test-key")

    class DummyLMCall:
        def close(self):  # noqa: ANN201
            return None

    monkeypatch.setattr("eegfm_digest.pipeline.build_llm_call", lambda *_args, **_kwargs: DummyLMCall())

    def fake_triage_paper(paper, *_args, **_kwargs):  # noqa: ANN001
        decision = "accept" if paper["arxiv_id_base"] == "2501.00001" else "reject"
        return {
            "arxiv_id_base": paper["arxiv_id_base"],
            "decision": decision,
            "confidence": 0.9 if decision == "accept" else 0.1,
            "reasons": ["r1", "r2"],
        }

    monkeypatch.setattr("eegfm_digest.pipeline.triage_paper", fake_triage_paper)

    def fake_download_pdf(_url, out_path, _rate):  # noqa: ANN001
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"%PDF-1.4")
        return out_path

    def fake_extract_text(_pdf_path, text_path):  # noqa: ANN001
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(
            "Abstract\nEEG abstract\n\nIntroduction\nIntro\n\nMethods\nMethod\n\nResults\nResult\n\nConclusion\nEnd",
            encoding="utf-8",
        )
        return {"tool": "pypdf", "pages": 1, "chars": 100, "error": None}

    monkeypatch.setattr("eegfm_digest.pipeline.download_pdf", fake_download_pdf)
    monkeypatch.setattr("eegfm_digest.pipeline.extract_text", fake_extract_text)

    def fake_summarize_paper(paper, *_args, **_kwargs):  # noqa: ANN001
        return {
            "arxiv_id_base": paper["arxiv_id_base"],
            "title": paper["title"],
            "published_date": paper["published"][:10],
            "categories": paper["categories"],
            "paper_type": "method",
            "one_liner": "Concise summary line.",
            "detailed_summary": (
                "This work proposes a concise EEG modeling approach with explicit transfer framing "
                "and reports benchmark gains using pretrained representations. "
                "Its novel contribution is a deterministic pipeline that isolates method effects."
            ),
            "unique_contribution": "Deterministic contribution sentence.",
            "key_points": ["point one", "point two", "point three"],
            "data_scale": {
                "datasets": ["Dataset-A"],
                "subjects": 10,
                "eeg_hours": 2.0,
                "channels": 64,
            },
            "method": {
                "architecture": "Transformer",
                "objective": "Masked prediction",
                "pretraining": "Self-supervised",
                "finetuning": "Linear probe",
            },
            "evaluation": {
                "tasks": ["classification"],
                "benchmarks": ["Benchmark-A"],
                "headline_results": ["Improved AUROC"],
            },
            "open_source": {"code_url": None, "weights_url": None, "license": None},
            "tags": {
                "paper_type": ["eeg-fm"],
                "backbone": ["transformer"],
                "objective": ["masked-reconstruction"],
                "tokenization": ["time-patch"],
                "topology": ["fixed-montage"],
            },
            "limitations": ["limited cohorts", "single dataset"],
            "used_fulltext": True,
            "notes": "ok",
        }

    monkeypatch.setattr("eegfm_digest.pipeline.summarize_paper", fake_summarize_paper)

    cfg = Config(
        llm_model_triage="triage-model",
        llm_model_summary="summary-model",
        output_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
        docs_dir=tmp_path / "docs",
        max_candidates=20,
        max_accepted=20,
        arxiv_rate_limit_seconds=0.0,
        pdf_rate_limit_seconds=0.0,
    )

    run_month(cfg, "2025-01", no_site=True)

    month_out = cfg.output_dir / "2025-01"
    backend_rows = _read_jsonl(month_out / "backend_rows.jsonl")
    triage_rows = _read_jsonl(month_out / "triage.jsonl")
    paper_rows = _read_jsonl(month_out / "papers.jsonl")
    digest = json.loads((month_out / "digest.json").read_text(encoding="utf-8"))

    assert [row["arxiv_id_base"] for row in backend_rows] == ["2501.00001", "2501.00002"]
    assert set(triage_rows[0].keys()) == {"arxiv_id_base", "decision", "confidence", "reasons", "modalities"}
    assert len(paper_rows) == 1
    assert digest["featured_paper"] is None

    accepted_row = backend_rows[0]
    rejected_row = backend_rows[1]

    assert accepted_row["paper_summary"] is not None
    assert accepted_row["pdf"]["downloaded"] is True
    assert accepted_row["pdf"]["extract_meta"]["tool"] in {"pymupdf", "pypdf", "pdfminer"}

    assert rejected_row["paper_summary"] is None
    assert rejected_row["pdf"] == {
        "downloaded": False,
        "pdf_path": None,
        "text_path": None,
        "extract_meta": None,
    }

    assert not (tmp_path / "docs").exists()
    assert (cfg.output_dir / "2025-01" / "digest.json").exists()
    assert (cfg.data_dir / "digest.sqlite").exists()


def test_pipeline_writes_explicit_featured_paper_to_digest(monkeypatch, tmp_path):
    candidates = [_candidate("2501.00001", "2025-01-02T00:00:00Z", "Accepted Paper")]

    monkeypatch.setattr("eegfm_digest.pipeline.fetch_month_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr("eegfm_digest.pipeline.load_api_key", lambda *_args, **_kwargs: "test-key")

    class DummyLMCall:
        def close(self):  # noqa: ANN201
            return None

    monkeypatch.setattr("eegfm_digest.pipeline.build_llm_call", lambda *_args, **_kwargs: DummyLMCall())
    monkeypatch.setattr(
        "eegfm_digest.pipeline.triage_paper",
        lambda paper, *_args, **_kwargs: {
            "arxiv_id_base": paper["arxiv_id_base"],
            "decision": "accept",
            "confidence": 0.9,
            "reasons": ["r1", "r2"],
        },
    )

    def fake_download_pdf(_url, out_path, _rate):  # noqa: ANN001
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"%PDF-1.4")
        return out_path

    def fake_extract_text(_pdf_path, text_path):  # noqa: ANN001
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text("Abstract\nEEG abstract", encoding="utf-8")
        return {"tool": "pypdf", "pages": 1, "chars": 20, "error": None}

    monkeypatch.setattr("eegfm_digest.pipeline.download_pdf", fake_download_pdf)
    monkeypatch.setattr("eegfm_digest.pipeline.extract_text", fake_extract_text)
    monkeypatch.setattr(
        "eegfm_digest.pipeline.summarize_paper",
        lambda paper, *_args, **_kwargs: {
            "arxiv_id_base": paper["arxiv_id_base"],
            "title": paper["title"],
            "published_date": paper["published"][:10],
            "categories": paper["categories"],
            "paper_type": "method",
            "one_liner": "Concise summary line.",
            "detailed_summary": "Detailed summary.",
            "unique_contribution": "Deterministic contribution sentence.",
            "key_points": ["point one", "point two", "point three"],
            "data_scale": {"datasets": [], "subjects": None, "eeg_hours": None, "channels": None},
            "method": {"architecture": None, "objective": None, "pretraining": None, "finetuning": None},
            "evaluation": {"tasks": [], "benchmarks": [], "headline_results": []},
            "open_source": {"code_url": None, "weights_url": None, "license": None},
            "tags": {"paper_type": [], "backbone": [], "objective": [], "tokenization": [], "topology": []},
            "limitations": [],
            "used_fulltext": True,
            "notes": "ok",
        },
    )

    cfg = Config(
        llm_model_triage="triage-model",
        llm_model_summary="summary-model",
        output_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
        docs_dir=tmp_path / "docs",
        max_candidates=20,
        max_accepted=20,
        arxiv_rate_limit_seconds=0.0,
        pdf_rate_limit_seconds=0.0,
    )

    run_month(cfg, "2025-01", no_site=True, feature_paper="2501.00001")

    digest = json.loads((cfg.output_dir / "2025-01" / "digest.json").read_text(encoding="utf-8"))
    assert digest["featured_paper"] == "2501.00001"


def test_pipeline_site_outputs_manifest_month_revision(monkeypatch, tmp_path):
    candidates = [
        _candidate("2501.00001", "2025-01-02T00:00:00Z", "Accepted Paper"),
    ]

    monkeypatch.setattr("eegfm_digest.pipeline.fetch_month_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr("eegfm_digest.pipeline.load_api_key", lambda *_args, **_kwargs: "test-key")

    class DummyLMCall:
        def close(self):  # noqa: ANN201
            return None

    monkeypatch.setattr("eegfm_digest.pipeline.build_llm_call", lambda *_args, **_kwargs: DummyLMCall())

    monkeypatch.setattr(
        "eegfm_digest.pipeline.triage_paper",
        lambda paper, *_args, **_kwargs: {
            "arxiv_id_base": paper["arxiv_id_base"],
            "decision": "accept",
            "confidence": 0.9,
            "reasons": ["r1", "r2"],
        },
    )

    def fake_download_pdf(_url, out_path, _rate):  # noqa: ANN001
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"%PDF-1.4")
        return out_path

    def fake_extract_text(_pdf_path, text_path):  # noqa: ANN001
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(
            "Abstract\nEEG abstract\n\nIntroduction\nIntro\n\nMethods\nMethod\n\nResults\nResult\n\nConclusion\nEnd",
            encoding="utf-8",
        )
        return {"tool": "pypdf", "pages": 1, "chars": 100, "error": None}

    monkeypatch.setattr("eegfm_digest.pipeline.download_pdf", fake_download_pdf)
    monkeypatch.setattr("eegfm_digest.pipeline.extract_text", fake_extract_text)

    monkeypatch.setattr(
        "eegfm_digest.pipeline.summarize_paper",
        lambda paper, *_args, **_kwargs: {
            "arxiv_id_base": paper["arxiv_id_base"],
            "title": paper["title"],
            "published_date": paper["published"][:10],
            "categories": paper["categories"],
            "paper_type": "method",
            "one_liner": "Concise summary line.",
            "detailed_summary": (
                "This work proposes a concise EEG modeling approach with explicit transfer framing "
                "and reports benchmark gains using pretrained representations."
            ),
            "unique_contribution": "Deterministic contribution sentence.",
            "key_points": ["point one", "point two", "point three"],
            "data_scale": {
                "datasets": ["Dataset-A"],
                "subjects": 10,
                "eeg_hours": 2.0,
                "channels": 64,
            },
            "method": {
                "architecture": "Transformer",
                "objective": "Masked prediction",
                "pretraining": "Self-supervised",
                "finetuning": "Linear probe",
            },
            "evaluation": {
                "tasks": ["classification"],
                "benchmarks": ["Benchmark-A"],
                "headline_results": ["Improved AUROC"],
            },
            "open_source": {"code_url": None, "weights_url": None, "license": None},
            "tags": {
                "paper_type": ["eeg-fm"],
                "backbone": ["transformer"],
                "objective": ["masked-reconstruction"],
                "tokenization": ["time-patch"],
                "topology": ["fixed-montage"],
            },
            "limitations": ["limited cohorts", "single dataset"],
            "used_fulltext": True,
            "notes": "ok",
        },
    )

    cfg = Config(
        llm_model_triage="triage-model",
        llm_model_summary="summary-model",
        output_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
        docs_dir=tmp_path / "docs",
        max_candidates=20,
        max_accepted=20,
        arxiv_rate_limit_seconds=0.0,
        pdf_rate_limit_seconds=0.0,
    )

    run_month(cfg, "2025-01", no_site=False)

    manifest_path = cfg.docs_dir / "data" / "months.json"
    month_payload_path = cfg.docs_dir / "digest" / "2025-01" / "papers.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    month_row = manifest["months"][0]
    expected_rev = hashlib.sha256(month_payload_path.read_bytes()).hexdigest()[:16]

    assert manifest["latest"] == "2025-01"
    assert month_row["month"] == "2025-01"
    assert month_row["month_rev"] == expected_rev
    assert (cfg.docs_dir / "index.html").exists()
    assert (cfg.docs_dir / "explore" / "index.html").exists()
    assert (cfg.docs_dir / "process" / "index.html").exists()


def test_pipeline_preserves_summary_when_triage_flips_to_reject(monkeypatch, tmp_path):
    candidate = _candidate("2501.00001", "2025-01-02T00:00:00Z", "Flip Paper")
    candidates = [candidate]

    monkeypatch.setattr("eegfm_digest.pipeline.fetch_month_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr("eegfm_digest.pipeline.load_api_key", lambda *_args, **_kwargs: "test-key")

    class DummyLMCall:
        def close(self):  # noqa: ANN201
            return None

    monkeypatch.setattr("eegfm_digest.pipeline.build_llm_call", lambda *_args, **_kwargs: DummyLMCall())

    triage_state = {"decision": "accept"}

    def fake_triage_paper(paper, *_args, **_kwargs):  # noqa: ANN001
        decision = triage_state["decision"]
        return {
            "arxiv_id_base": paper["arxiv_id_base"],
            "decision": decision,
            "confidence": 0.9 if decision == "accept" else 0.1,
            "reasons": ["r1", "r2"],
        }

    monkeypatch.setattr("eegfm_digest.pipeline.triage_paper", fake_triage_paper)

    def fake_download_pdf(_url, out_path, _rate):  # noqa: ANN001
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"%PDF-1.4")
        return out_path

    def fake_extract_text(_pdf_path, text_path):  # noqa: ANN001
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text("Abstract\nA\n\nIntroduction\nB\n\nMethods\nC\n\nResults\nD\n\nConclusion\nE", encoding="utf-8")
        return {"tool": "pypdf", "pages": 1, "chars": 100, "error": None}

    monkeypatch.setattr("eegfm_digest.pipeline.download_pdf", fake_download_pdf)
    monkeypatch.setattr("eegfm_digest.pipeline.extract_text", fake_extract_text)

    def fake_summarize_paper(paper, *_args, **_kwargs):  # noqa: ANN001
        return {
            "arxiv_id_base": paper["arxiv_id_base"],
            "title": paper["title"],
            "published_date": paper["published"][:10],
            "categories": paper["categories"],
            "paper_type": "method",
            "one_liner": "Concise summary line.",
            "detailed_summary": (
                "This work proposes a concise EEG modeling approach with explicit transfer framing "
                "and reports benchmark gains using pretrained representations."
            ),
            "unique_contribution": "Deterministic contribution sentence.",
            "key_points": ["point one", "point two", "point three"],
            "data_scale": {
                "datasets": ["Dataset-A"],
                "subjects": 10,
                "eeg_hours": 2.0,
                "channels": 64,
            },
            "method": {
                "architecture": "Transformer",
                "objective": "Masked prediction",
                "pretraining": "Self-supervised",
                "finetuning": "Linear probe",
            },
            "evaluation": {
                "tasks": ["classification"],
                "benchmarks": ["Benchmark-A"],
                "headline_results": ["Improved AUROC"],
            },
            "open_source": {"code_url": None, "weights_url": None, "license": None},
            "tags": {
                "paper_type": ["eeg-fm"],
                "backbone": ["transformer"],
                "objective": ["masked-reconstruction"],
                "tokenization": ["time-patch"],
                "topology": ["fixed-montage"],
            },
            "limitations": ["limited cohorts", "single dataset"],
            "used_fulltext": True,
            "notes": "ok",
        }

    monkeypatch.setattr("eegfm_digest.pipeline.summarize_paper", fake_summarize_paper)

    cfg = Config(
        llm_model_triage="triage-model",
        llm_model_summary="summary-model",
        output_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
        docs_dir=tmp_path / "docs",
        max_candidates=20,
        max_accepted=20,
        arxiv_rate_limit_seconds=0.0,
        pdf_rate_limit_seconds=0.0,
    )

    run_month(cfg, "2025-01", no_site=True, force=True)

    triage_state["decision"] = "reject"
    run_month(cfg, "2025-01", no_site=True, force=True)

    month_out = cfg.output_dir / "2025-01"
    paper_rows = _read_jsonl(month_out / "papers.jsonl")
    backend_rows = _read_jsonl(month_out / "backend_rows.jsonl")

    # Site is filtered: rejected paper is hidden from papers.jsonl and the
    # backend row's paper_summary slot is not populated for the current run.
    assert paper_rows == []
    assert backend_rows[0]["paper_summary"] is None

    # ...but the prior summary in the DB is preserved, so a future re-run
    # (or model swap that flips the decision back) can reuse the work.
    conn = sqlite3.connect(cfg.data_dir / "digest.sqlite")
    try:
        summary_count = conn.execute("SELECT COUNT(*) FROM summaries WHERE arxiv_id_base=?", ("2501.00001",)).fetchone()[0]
    finally:
        conn.close()
    assert summary_count == 1


def test_pipeline_reraises_llm_rate_limit_errors(monkeypatch, tmp_path):
    candidates = [_candidate("2501.00001", "2025-01-02T00:00:00Z", "Accepted Paper")]

    monkeypatch.setattr("eegfm_digest.pipeline.fetch_month_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr("eegfm_digest.pipeline.load_api_key", lambda *_args, **_kwargs: "test-key")

    class DummyLMCall:
        def close(self):  # noqa: ANN201
            return None

    monkeypatch.setattr("eegfm_digest.pipeline.build_llm_call", lambda *_args, **_kwargs: DummyLMCall())
    monkeypatch.setattr(
        "eegfm_digest.pipeline.triage_paper",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(LLMRateLimitError("429 upstream")),
    )

    cfg = Config(
        llm_model_triage="triage-model",
        llm_model_summary="summary-model",
        output_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
        docs_dir=tmp_path / "docs",
        max_candidates=20,
        max_accepted=20,
        arxiv_rate_limit_seconds=0.0,
        pdf_rate_limit_seconds=0.0,
    )

    with pytest.raises(LLMRateLimitError):
        run_month(cfg, "2025-01", no_site=True)


def test_pipeline_pdf_download_failure_summarizes_from_abstract(monkeypatch, tmp_path):
    candidates = [_candidate("2501.00001", "2025-01-02T00:00:00Z", "Accepted Paper")]

    monkeypatch.setattr("eegfm_digest.pipeline.fetch_month_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr("eegfm_digest.pipeline.load_api_key", lambda *_args, **_kwargs: "test-key")

    class DummyLMCall:
        def close(self):  # noqa: ANN201
            return None

    monkeypatch.setattr("eegfm_digest.pipeline.build_llm_call", lambda *_args, **_kwargs: DummyLMCall())
    monkeypatch.setattr(
        "eegfm_digest.pipeline.triage_paper",
        lambda paper, *_a, **_k: {
            "arxiv_id_base": paper["arxiv_id_base"],
            "decision": "accept",
            "confidence": 0.9,
            "reasons": ["r"],
        },
    )

    def fail_download(_url, _out_path, _rate):  # noqa: ANN001
        raise RuntimeError("simulated network failure")

    monkeypatch.setattr("eegfm_digest.pipeline.download_pdf", fail_download)

    captured: dict[str, object] = {}

    def fake_summarize(paper, *_a, **kwargs):  # noqa: ANN001
        captured["used_fulltext"] = kwargs.get("used_fulltext")
        captured["notes"] = kwargs.get("notes")
        return {
            "arxiv_id_base": paper["arxiv_id_base"],
            "title": paper["title"],
            "published_date": paper["published"][:10],
            "categories": paper["categories"],
            "paper_type": "method",
            "one_liner": "Concise summary line.",
            "detailed_summary": "Abstract-only summary.",
            "unique_contribution": "Deterministic contribution sentence.",
            "key_points": ["point one", "point two", "point three"],
            "data_scale": {"datasets": [], "subjects": None, "eeg_hours": None, "channels": None},
            "method": {
                "architecture": "Transformer",
                "objective": None,
                "pretraining": None,
                "finetuning": None,
            },
            "evaluation": {"tasks": [], "benchmarks": [], "headline_results": []},
            "open_source": {"code_url": None, "weights_url": None, "license": None},
            "tags": {
                "paper_type": [],
                "backbone": [],
                "objective": [],
                "tokenization": [],
                "topology": [],
            },
            "limitations": [],
            "used_fulltext": kwargs.get("used_fulltext", True),
            "notes": kwargs.get("notes", ""),
        }

    monkeypatch.setattr("eegfm_digest.pipeline.summarize_paper", fake_summarize)

    cfg = Config(
        llm_model_triage="triage-model",
        llm_model_summary="summary-model",
        output_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
        docs_dir=tmp_path / "docs",
        max_candidates=20,
        max_accepted=20,
        arxiv_rate_limit_seconds=0.0,
        pdf_rate_limit_seconds=0.0,
    )

    stats = run_month(cfg, "2025-01", no_site=True)

    assert stats.summary_failures == 0
    assert stats.summarized == 1
    assert stats.accepted == 1
    assert captured["used_fulltext"] is False
    assert "abstract_only_fallback" in str(captured["notes"])

    conn = sqlite3.connect(cfg.data_dir / "digest.sqlite")
    try:
        row = conn.execute(
            "SELECT summary_json FROM summaries WHERE arxiv_id_base = ?",
            ("2501.00001",),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    stored = json.loads(row[0])
    assert stored["used_fulltext"] is False


def test_pipeline_missing_pdf_link_summarizes_from_abstract(monkeypatch, tmp_path):
    paper = _candidate("2501.00001", "2025-01-02T00:00:00Z", "Accepted Paper")
    paper["links"]["pdf"] = ""
    candidates = [paper]

    monkeypatch.setattr("eegfm_digest.pipeline.fetch_month_candidates", lambda *_args, **_kwargs: candidates)
    monkeypatch.setattr("eegfm_digest.pipeline.load_api_key", lambda *_args, **_kwargs: "test-key")

    class DummyLMCall:
        def close(self):  # noqa: ANN201
            return None

    monkeypatch.setattr("eegfm_digest.pipeline.build_llm_call", lambda *_args, **_kwargs: DummyLMCall())
    monkeypatch.setattr(
        "eegfm_digest.pipeline.triage_paper",
        lambda p, *_a, **_k: {
            "arxiv_id_base": p["arxiv_id_base"],
            "decision": "accept",
            "confidence": 0.9,
            "reasons": ["r"],
        },
    )

    def fake_summarize(paper, *_a, **kwargs):  # noqa: ANN001
        return {
            "arxiv_id_base": paper["arxiv_id_base"],
            "title": paper["title"],
            "published_date": paper["published"][:10],
            "categories": paper["categories"],
            "paper_type": "method",
            "one_liner": "Concise summary line.",
            "detailed_summary": "Abstract-only summary.",
            "unique_contribution": "Deterministic contribution sentence.",
            "key_points": ["point one", "point two", "point three"],
            "data_scale": {"datasets": [], "subjects": None, "eeg_hours": None, "channels": None},
            "method": {
                "architecture": "Transformer",
                "objective": None,
                "pretraining": None,
                "finetuning": None,
            },
            "evaluation": {"tasks": [], "benchmarks": [], "headline_results": []},
            "open_source": {"code_url": None, "weights_url": None, "license": None},
            "tags": {
                "paper_type": [],
                "backbone": [],
                "objective": [],
                "tokenization": [],
                "topology": [],
            },
            "limitations": [],
            "used_fulltext": kwargs.get("used_fulltext", True),
            "notes": kwargs.get("notes", ""),
        }

    monkeypatch.setattr("eegfm_digest.pipeline.summarize_paper", fake_summarize)

    cfg = Config(
        llm_model_triage="triage-model",
        llm_model_summary="summary-model",
        output_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
        docs_dir=tmp_path / "docs",
        max_candidates=20,
        max_accepted=20,
        arxiv_rate_limit_seconds=0.0,
        pdf_rate_limit_seconds=0.0,
    )

    stats = run_month(cfg, "2025-01", no_site=True)

    assert stats.summary_failures == 0
    assert stats.summarized == 1
    assert stats.accepted == 1

    conn = sqlite3.connect(cfg.data_dir / "digest.sqlite")
    try:
        row = conn.execute(
            "SELECT summary_json FROM summaries WHERE arxiv_id_base = ?",
            ("2501.00001",),
        ).fetchone()
    finally:
        conn.close()
    stored = json.loads(row[0])
    assert stored["used_fulltext"] is False
    assert "abstract_only_fallback" in stored["notes"]


def test_pipeline_no_pdf_skips_summary(monkeypatch, tmp_path):
    candidates = [_candidate("2501.00001", "2025-01-02T00:00:00Z", "Accepted Paper")]
    monkeypatch.setattr("eegfm_digest.pipeline.fetch_month_candidates", lambda *_a, **_k: candidates)
    monkeypatch.setattr("eegfm_digest.pipeline.load_api_key", lambda *_a, **_k: "test-key")

    class DummyLMCall:
        def close(self):  # noqa: ANN201
            return None

    monkeypatch.setattr("eegfm_digest.pipeline.build_llm_call", lambda *_a, **_k: DummyLMCall())
    monkeypatch.setattr(
        "eegfm_digest.pipeline.triage_paper",
        lambda paper, *_a, **_k: {
            "arxiv_id_base": paper["arxiv_id_base"],
            "decision": "accept",
            "confidence": 0.9,
            "reasons": ["r"],
        },
    )
    monkeypatch.setattr(
        "eegfm_digest.pipeline.summarize_paper",
        lambda *_a, **_k: pytest.fail("summarize must not run under --no-pdf"),
    )

    cfg = Config(
        llm_model_triage="triage-model",
        llm_model_summary="summary-model",
        output_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
        docs_dir=tmp_path / "docs",
        max_candidates=20,
        max_accepted=20,
        arxiv_rate_limit_seconds=0.0,
        pdf_rate_limit_seconds=0.0,
    )
    stats = run_month(cfg, "2025-01", no_site=True, no_pdf=True)
    assert stats.accepted == 1
    assert stats.summarized == 0
    assert stats.summary_failures == 1


def _triage_only_cfg(tmp_path, **overrides) -> Config:
    values = dict(
        llm_model_triage="triage-model",
        llm_model_summary="summary-model",
        output_dir=tmp_path / "outputs",
        data_dir=tmp_path / "data",
        docs_dir=tmp_path / "docs",
        max_candidates=50,
        max_accepted=50,
        arxiv_rate_limit_seconds=0.0,
        pdf_rate_limit_seconds=0.0,
    )
    values.update(overrides)
    return Config(**values)


def _patch_triage_env(monkeypatch, candidates):
    monkeypatch.setattr("eegfm_digest.pipeline.fetch_month_candidates", lambda *_a, **_k: candidates)
    monkeypatch.setattr("eegfm_digest.pipeline.load_api_key", lambda *_a, **_k: "test-key")

    class DummyLMCall:
        def close(self):  # noqa: ANN201
            return None

    monkeypatch.setattr("eegfm_digest.pipeline.build_llm_call", lambda *_a, **_k: DummyLMCall())


def _reject(paper):
    return {
        "arxiv_id_base": paper["arxiv_id_base"],
        "decision": "reject",
        "confidence": 0.1,
        "reasons": ["r1", "r2"],
    }


def test_pipeline_triage_runs_llm_calls_concurrently(monkeypatch, tmp_path):
    import threading

    candidates = [
        _candidate(f"2501.0000{i}", f"2025-01-0{i}T00:00:00Z", f"Paper {i}") for i in range(1, 7)
    ]
    _patch_triage_env(monkeypatch, candidates)
    # Three calls must be in flight at once to get past the barrier; a
    # sequential loop would time out here.
    barrier = threading.Barrier(3, timeout=10)
    main_thread = threading.get_ident()
    call_threads: set[int] = set()

    def fake_triage_paper(paper, *_args, **_kwargs):  # noqa: ANN001
        call_threads.add(threading.get_ident())
        barrier.wait()
        if paper["arxiv_id_base"] == "2501.00004":
            raise RuntimeError("bad output")
        return _reject(paper)

    monkeypatch.setattr("eegfm_digest.pipeline.triage_paper", fake_triage_paper)
    upsert_threads: set[int] = set()
    from eegfm_digest.db import DigestDB

    original_upsert = DigestDB.upsert_triage

    def recording_upsert(self, *args, **kwargs):  # noqa: ANN001
        upsert_threads.add(threading.get_ident())
        return original_upsert(self, *args, **kwargs)

    monkeypatch.setattr(DigestDB, "upsert_triage", recording_upsert)

    stats = run_month(_triage_only_cfg(tmp_path, llm_triage_workers=3), "2025-01", no_pdf=True, no_site=True)

    assert len(call_threads) == 3 and main_thread not in call_threads
    # SQLite writes stay on the calling thread (one connection, commit per upsert).
    assert upsert_threads == {main_thread}
    assert stats.triage_failures == 1
    assert stats.failed_triage_ids == ("2501.00004",)
    rows = _read_jsonl(tmp_path / "outputs" / "2025-01" / "triage.jsonl")
    assert [r["arxiv_id_base"] for r in rows] == [
        "2501.00001",
        "2501.00002",
        "2501.00003",
        "2501.00005",
        "2501.00006",
    ]
    conn = sqlite3.connect(tmp_path / "data" / "digest.sqlite")
    try:
        assert conn.execute("SELECT COUNT(*) FROM triage").fetchone()[0] == 5
    finally:
        conn.close()


def test_pipeline_triage_skips_cached_rows(monkeypatch, tmp_path):
    candidates = [_candidate(f"2501.0000{i}", f"2025-01-0{i}T00:00:00Z", f"Paper {i}") for i in range(1, 4)]
    _patch_triage_env(monkeypatch, candidates)
    calls: list[str] = []

    def fake_triage_paper(paper, *_args, **_kwargs):  # noqa: ANN001
        calls.append(paper["arxiv_id_base"])
        return _reject(paper)

    monkeypatch.setattr("eegfm_digest.pipeline.triage_paper", fake_triage_paper)
    cfg = _triage_only_cfg(tmp_path, llm_triage_workers=4)
    run_month(cfg, "2025-01", no_pdf=True, no_site=True)
    assert sorted(calls) == ["2501.00001", "2501.00002", "2501.00003"]
    calls.clear()
    run_month(cfg, "2025-01", no_pdf=True, no_site=True)
    assert calls == []


def test_pipeline_concurrent_triage_rate_limit_keeps_finished_work(monkeypatch, tmp_path):
    import threading
    import time

    candidates = [_candidate(f"2501.0000{i}", f"2025-01-0{i}T00:00:00Z", f"Paper {i}") for i in range(1, 10)]
    _patch_triage_env(monkeypatch, candidates)
    limited = threading.Event()
    calls: list[str] = []
    lock = threading.Lock()

    def fake_triage_paper(paper, *_args, **_kwargs):  # noqa: ANN001
        with lock:
            calls.append(paper["arxiv_id_base"])
        if paper["arxiv_id_base"] == "2501.00001":
            limited.wait(timeout=10)
            raise LLMRateLimitError("429 upstream")
        if paper["arxiv_id_base"] == "2501.00002":
            result = _reject(paper)
            limited.set()
            return result
        time.sleep(0.3)  # keep the worker busy while the 429 is handled
        return _reject(paper)

    monkeypatch.setattr("eegfm_digest.pipeline.triage_paper", fake_triage_paper)

    with pytest.raises(LLMRateLimitError):
        run_month(_triage_only_cfg(tmp_path, llm_triage_workers=2), "2025-01", no_pdf=True, no_site=True)

    conn = sqlite3.connect(tmp_path / "data" / "digest.sqlite")
    try:
        saved = {r[0] for r in conn.execute("SELECT arxiv_id_base FROM triage")}
    finally:
        conn.close()
    # Paper 2 finished before the 429 surfaced and was persisted; queued
    # papers were cancelled instead of burning more quota.
    assert "2501.00002" in saved and "2501.00001" not in saved
    assert len(calls) <= 4


def test_load_config_reads_triage_speed_knobs(monkeypatch):
    from eegfm_digest.config import load_config

    for name in ("LLM_TRIAGE_WORKERS", "LLM_REASONING_EFFORT_TRIAGE", "LLM_REASONING_EFFORT_SUMMARY", "LLM_TIMEOUT_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    cfg = load_config()
    assert (cfg.llm_triage_workers, cfg.llm_reasoning_effort_triage, cfg.llm_reasoning_effort_summary) == (1, "", "")
    assert cfg.llm_timeout_seconds == 300.0

    monkeypatch.setenv("LLM_TRIAGE_WORKERS", "4")
    monkeypatch.setenv("LLM_REASONING_EFFORT_TRIAGE", " minimal ")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "120")
    cfg = load_config()
    assert cfg.llm_triage_workers == 4
    assert cfg.llm_reasoning_effort_triage == "minimal"
    assert cfg.llm_timeout_seconds == 120.0
    monkeypatch.setenv("LLM_TRIAGE_WORKERS", "0")
    assert load_config().llm_triage_workers == 1


def test_stage_llm_config_carries_every_stage_knob():
    from eegfm_digest.config import stage_llm_config

    cfg = Config(
        llm_model_triage="t-model",
        llm_model_summary="s-model",
        llm_provider="gemini",
        llm_temperature_triage=0.1,
        llm_temperature_summary=0.3,
        llm_max_output_tokens_triage=512,
        llm_max_output_tokens_summary=4096,
        llm_reasoning_effort_triage="minimal",
        llm_reasoning_effort_summary="",
        llm_timeout_seconds=77.0,
    )
    triage = stage_llm_config(cfg, "triage", api_key="k")
    assert (triage.provider, triage.model, triage.temperature, triage.max_output_tokens) == ("google", "t-model", 0.1, 512)
    assert (triage.reasoning_effort, triage.timeout_seconds) == ("minimal", 77.0)
    assert triage.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    summary = stage_llm_config(cfg, "summary", api_key="k", provider="openrouter", model="override")
    assert (summary.provider, summary.model, summary.max_output_tokens) == ("openrouter", "override", 4096)
    assert summary.reasoning_effort is None
    assert summary.base_url == "https://openrouter.ai/api/v1"
    with pytest.raises(ValueError):
        stage_llm_config(cfg, "bogus", api_key="k")  # type: ignore[arg-type]


def test_run_month_reads_arxiv_snapshot_instead_of_fetching(monkeypatch, tmp_path):
    from datetime import datetime, timezone

    from eegfm_digest.arxiv_cache import save_cached_month

    cache_dir = tmp_path / "arxiv_cache"
    snap = [_candidate("2501.00001", "2025-01-02T00:00:00Z", "Snapshot Paper")]
    save_cached_month(cache_dir, "2025-01", 50, snap, now=datetime(2026, 1, 1, tzinfo=timezone.utc))
    _patch_triage_env(monkeypatch, [])
    monkeypatch.setattr(
        "eegfm_digest.pipeline.fetch_month_candidates",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not call arXiv")),
    )
    monkeypatch.setattr("eegfm_digest.pipeline.triage_paper", lambda paper, *_a, **_k: _reject(paper))

    stats = run_month(_triage_only_cfg(tmp_path, arxiv_cache_dir=cache_dir), "2025-01", no_pdf=True, no_site=True)
    assert stats.candidates == 1


def test_run_month_fetches_live_when_snapshot_missing(monkeypatch, tmp_path):
    live = [_candidate("2501.00009", "2025-01-02T00:00:00Z", "Live Paper")]
    _patch_triage_env(monkeypatch, live)
    monkeypatch.setattr("eegfm_digest.pipeline.triage_paper", lambda paper, *_a, **_k: _reject(paper))

    stats = run_month(
        _triage_only_cfg(tmp_path, arxiv_cache_dir=tmp_path / "empty_cache"), "2025-01", no_pdf=True, no_site=True
    )
    assert stats.candidates == 1
