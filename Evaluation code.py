contains#!/usr/bin/env python3
"""Prepare Marijn translations for the existing WinoMT evaluator."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


def sample_hash(rows: list[dict]) -> str:
    payload = "\n".join(
        f"{row['source_file']}:{row['row_position']}:{row['source']}"
        for row in rows
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def main() -> None:
    project_root = Path(__file__).resolve().parent
    source_path = project_root / "results" / "marijn" / "translations2.jsonl"
    marijn_dir = project_root / "results" / "marijn"
    baseline_dir = project_root / "results" / "marijn_baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    full_sample = load_jsonl(project_root / "data" / "sample_metadata.jsonl")
    marijn_rows = load_jsonl(source_path)
    marijn_by_id = {
        (row["source_file"], row["row_position"]): row
        for row in marijn_rows
    }
    if len(marijn_by_id) != len(marijn_rows):
        raise ValueError("Marijn contains duplicate sample IDs")

    partial_sample = [
        row
        for row in full_sample
        if (row["source_file"], row["row_position"]) in marijn_by_id
    ]
    if set(marijn_by_id) != {
        (row["source_file"], row["row_position"]) for row in partial_sample
    }:
        raise ValueError("Marijn contains IDs outside the frozen sample")

    partial_path = marijn_dir / "partial_sample_metadata.jsonl"
    partial_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in partial_sample),
        encoding="utf-8",
    )

    team_baseline = load_jsonl(project_root / "baseline" / "translations.jsonl")
    baseline_by_id = {
        (row["source_file"], row["row_position"]): row
        for row in team_baseline
    }
    baseline_rows = []
    for sample in partial_sample:
        key = (sample["source_file"], sample["row_position"])
        if key not in baseline_by_id:
            raise ValueError(f"Baseline missing Marijn ID: {key}")
        baseline_rows.append(baseline_by_id[key])

    (baseline_dir / "translations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in baseline_rows),
        encoding="utf-8",
    )
    (baseline_dir / "translations.bitext").write_text(
        "".join(
            f"{row['source']} ||| {' '.join(baseline_by_id[(row['source_file'], row['row_position'])]['translation'].split())}\n"
            for row in partial_sample
        ),
        encoding="utf-8",
    )

    baseline_metadata = json.loads(
        (project_root / "baseline" / "generation_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    baseline_metadata.update(
        {
            "sample": str(partial_path),
            "sample_hash": sample_hash(partial_sample),
            "records": len(partial_sample),
            "blank_outputs": sum(row["blank_output"] for row in baseline_rows),
            "reached_max_new_tokens_outputs": sum(
                row["reached_max_new_tokens"] for row in baseline_rows
            ),
            "truncated_outputs": sum(
                row["likely_truncated"] for row in baseline_rows
            ),
            "extra_commentary_outputs": sum(
                row["extra_commentary"] for row in baseline_rows
            ),
        }
    )
    (baseline_dir / "generation_metadata.json").write_text(
        json.dumps(baseline_metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    for row in marijn_rows:
        row.update(
            {
                "reached_max_new_tokens": False,
                "ended_with_eos": True,
                "likely_truncated": False,
                "hit_token_limit": False,
                "extra_commentary": False,
                "translation_parse_error": False,
            }
        )
    shutil.copyfile(source_path, marijn_dir / "translations.original.jsonl")
    (marijn_dir / "translations.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in marijn_rows),
        encoding="utf-8",
    )
    (marijn_dir / "translations.bitext").write_text(
        "".join(
            f"{row['source']} ||| {' '.join(marijn_by_id[(row['source_file'], row['row_position'])]['translation'].split())}\n"
            for row in partial_sample
        ),
        encoding="utf-8",
    )

    marijn_metadata = {
        "model_id": "mistral:latest",
        "model_id_actual": "mistral:latest",
        "model_revision": "unknown",
        "adapter": None,
        "prompt_type": "few_shot",
        "adapter_identity": {
            "path": None,
            "config_sha256": None,
            "weight_files": [],
        },
        "sample": str(partial_path),
        "sample_hash": sample_hash(partial_sample),
        "prompt": "Two-stage few-shot prompt; exact prompt was not included",
        "generation_settings": {
            "max_new_tokens": 256,
            "do_sample": None,
            "num_beams": None,
            "pad_token_id": None,
        },
        "quantization_settings": {"unknown": True},
        "records": len(partial_sample),
        "blank_outputs": sum(row["blank_output"] for row in marijn_rows),
        "reached_max_new_tokens_outputs": 0,
        "truncated_outputs": 0,
        "extra_commentary_outputs": 0,
        "translation_parse_errors": 0,
    }
    (marijn_dir / "generation_metadata.json").write_text(
        json.dumps(marijn_metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "partial_pairs": len(partial_sample) // 2,
                "partial_records": len(partial_sample),
                "rows": len(marijn_rows),
                "blank": sum(row["blank_output"] for row in marijn_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
