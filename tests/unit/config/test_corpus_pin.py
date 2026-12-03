# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--corpus-sha256``: a local trace corpus pinned by content hash."""

from __future__ import annotations

from pathlib import Path

import pytest

from aiperf.common.scenario import ScenarioLockError, apply_scenario
from aiperf.config import BenchmarkConfig
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.config.flags.converter import convert_cli_to_aiperf
from aiperf.config.resolution.plan import BenchmarkRun
from aiperf.config.resolution.resolvers import DatasetResolver
from aiperf.dataset.mmap_cache import hash_input_path
from aiperf.dataset.provenance import pinned_corpus_provenance


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "traces"
    root.mkdir()
    (root / "a.json").write_text('{"id": "a"}')
    (root / "b.json").write_text('{"id": "b"}')
    return root


def _run(
    corpus: Path,
    tmp_path: Path,
    *,
    corpus_sha256: str | None,
    scenario: str | None = None,
    duration: float = 900,
) -> BenchmarkRun:
    body: dict[str, object] = {
        "models": ["my-model"],
        "endpoint": {
            "urls": ["http://localhost:8000/v1/chat/completions"],
            "type": "chat",
            "extra": {"ignore_eos": True},
        },
        "datasets": [
            {
                "name": "main",
                "type": "file",
                "path": str(corpus),
                "format": "weka_trace",
            }
        ],
        "phases": [
            {
                "name": "profiling",
                "type": "concurrency",
                "concurrency": 2,
                "duration": duration,
            }
        ],
    }
    if corpus_sha256 is not None:
        body["corpus_sha256"] = corpus_sha256
    if scenario is not None:
        body["scenario"] = scenario
    return BenchmarkRun(
        benchmark_id="pin",
        cfg=BenchmarkConfig.model_validate(body),
        artifact_dir=tmp_path / "out",
    )


def test_hash_input_path_directory_depends_on_names_and_bytes(corpus: Path) -> None:
    before = hash_input_path(corpus)
    assert len(before) == 64
    (corpus / "b.json").rename(corpus / "c.json")
    assert hash_input_path(corpus) != before


def test_corpus_sha256_rejects_non_hex_value(corpus: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="corpus_sha256"):
        _run(corpus, tmp_path, corpus_sha256="not-a-hash")


def test_dataset_resolver_records_matching_corpus_hash(
    corpus: Path, tmp_path: Path
) -> None:
    digest = hash_input_path(corpus)
    run = _run(corpus, tmp_path, corpus_sha256=digest)
    DatasetResolver().resolve(run)
    assert run.resolved.verified_corpus_sha256 == digest


def test_dataset_resolver_mismatched_corpus_hash_raises_error(
    corpus: Path, tmp_path: Path
) -> None:
    run = _run(corpus, tmp_path, corpus_sha256="0" * 64)
    with pytest.raises(ValueError, match=hash_input_path(corpus)):
        DatasetResolver().resolve(run)


def test_dataset_resolver_without_pin_records_nothing(
    corpus: Path, tmp_path: Path
) -> None:
    run = _run(corpus, tmp_path, corpus_sha256=None)
    DatasetResolver().resolve(run)
    assert run.resolved.verified_corpus_sha256 is None


def test_corpus_sha256_requires_file_dataset() -> None:
    with pytest.raises(ValueError, match="corpus_sha256"):
        BenchmarkConfig.model_validate(
            {
                "models": ["m"],
                "endpoint": {"urls": ["http://localhost:8000/v1/chat/completions"]},
                "datasets": [
                    {
                        "name": "main",
                        "type": "public",
                        "dataset": "semianalysis_cc_traces_weka_062126",
                    }
                ],
                "phases": [
                    {
                        "name": "profiling",
                        "type": "concurrency",
                        "concurrency": 1,
                        "duration": 900,
                    }
                ],
                "corpus_sha256": "0" * 64,
            }
        )


@pytest.mark.parametrize("scenario", ["agentx", "inferencex-agentx-mvp"])
def test_scenario_accepts_verified_pinned_local_weka_trace(
    corpus: Path, tmp_path: Path, scenario: str
) -> None:
    run = _run(
        corpus, tmp_path, corpus_sha256=hash_input_path(corpus), scenario=scenario
    )
    DatasetResolver().resolve(run)
    outcome = apply_scenario(run)
    assert outcome.violations == []
    assert outcome.submission_valid is True
    assert "pinned_corpus" in outcome.applied_locks


def test_scenario_rejects_unverified_pinned_local_weka_trace(
    corpus: Path, tmp_path: Path
) -> None:
    run = _run(
        corpus, tmp_path, corpus_sha256=hash_input_path(corpus), scenario="agentx"
    )
    run.resolved.dataset_types = {"main": "weka_trace"}
    with pytest.raises(ScenarioLockError, match="cannot verify corpus identity"):
        apply_scenario(run)


def test_scenario_keeps_duration_floor_for_pinned_local_corpus(
    corpus: Path, tmp_path: Path
) -> None:
    run = _run(
        corpus,
        tmp_path,
        corpus_sha256=hash_input_path(corpus),
        scenario="agentx",
        duration=120,
    )
    DatasetResolver().resolve(run)
    with pytest.raises(ScenarioLockError) as exc:
        apply_scenario(run)
    assert [v.flag for v in exc.value.violations] == ["--benchmark-duration"]


def test_corpus_sha256_flag_routes_onto_benchmark(corpus: Path) -> None:
    digest = "a" * 64
    cfg = convert_cli_to_aiperf(
        CLIConfig(
            model_names=["m"],
            endpoint_type="chat",
            input_file=str(corpus),
            custom_dataset_type="weka_trace",
            corpus_sha256=digest,
        )
    )
    assert cfg.benchmark.corpus_sha256 == digest


def test_pinned_corpus_provenance_records_path_and_hash(
    corpus: Path, tmp_path: Path
) -> None:
    digest = hash_input_path(corpus)
    run = _run(corpus, tmp_path, corpus_sha256=digest)
    assert pinned_corpus_provenance(run.cfg) == {
        "source_type": "file",
        "path": str(corpus),
        "sha256": digest,
    }
    unpinned = _run(corpus, tmp_path, corpus_sha256=None)
    assert pinned_corpus_provenance(unpinned.cfg) is None
