from __future__ import annotations

import base64
import json
from pathlib import Path

from backend.ingestion.parsers.fhir_parser import FhirParser


def _sample_bundle() -> dict:
    note_text = (
        "2024-05-01\n\n# Chief Complaint\nChest discomfort on exertion.\n\n"
        "# Allergies\nNo Known Allergies.\n\n# Assessment and Plan\nHypertension follow-up."
    )
    return {
        "resourceType": "Bundle",
        "type": "transaction",
        "entry": [
            {
                "resource": {
                    "resourceType": "Patient",
                    "id": "patient-1",
                    "name": [{"use": "official", "given": ["Jane"], "family": "Doe"}],
                    "gender": "female",
                    "birthDate": "1960-02-03",
                    "address": [{"line": ["10 Main St"], "city": "Boston", "state": "MA", "postalCode": "02101"}],
                }
            },
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "enc-1",
                    "status": "finished",
                    "class": {"code": "AMB", "display": "ambulatory"},
                    "type": [{"coding": [{"code": "185349003", "display": "Encounter for check up (procedure)"}]}],
                    "subject": {"reference": "urn:uuid:patient-1"},
                    "period": {"start": "2024-05-01T09:00:00Z", "end": "2024-05-01T09:30:00Z"},
                    "reasonCode": [{"coding": [{"code": "59621000", "display": "Essential hypertension (disorder)"}]}],
                }
            },
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": "cond-1",
                    "clinicalStatus": {"coding": [{"code": "active"}]},
                    "verificationStatus": {"coding": [{"code": "confirmed"}]},
                    "code": {"coding": [{"code": "59621000", "display": "Essential hypertension (disorder)"}]},
                    "subject": {"reference": "urn:uuid:patient-1"},
                    "encounter": {"reference": "urn:uuid:enc-1"},
                    "onsetDateTime": "2020-01-01",
                }
            },
            {
                "resource": {
                    "resourceType": "MedicationRequest",
                    "id": "med-1",
                    "status": "active",
                    "medicationCodeableConcept": {"coding": [{"code": "314076", "display": "lisinopril 10 MG Oral Tablet"}]},
                    "subject": {"reference": "urn:uuid:patient-1"},
                    "encounter": {"reference": "urn:uuid:enc-1"},
                    "authoredOn": "2024-05-01",
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": "obs-1",
                    "status": "final",
                    "category": [{"coding": [{"code": "vital-signs", "display": "Vital Signs"}]}],
                    "code": {"coding": [{"code": "8480-6", "display": "Systolic Blood Pressure"}]},
                    "subject": {"reference": "urn:uuid:patient-1"},
                    "encounter": {"reference": "urn:uuid:enc-1"},
                    "effectiveDateTime": "2024-05-01T09:05:00Z",
                    "valueQuantity": {"value": 128, "unit": "mm[Hg]"},
                }
            },
            {
                "resource": {
                    "resourceType": "DocumentReference",
                    "id": "note-1",
                    "status": "current",
                    "type": {"coding": [{"code": "34117-2", "display": "History and physical note"}]},
                    "subject": {"reference": "urn:uuid:patient-1"},
                    "date": "2024-05-01T09:30:00Z",
                    "author": [{"display": "Dr. Ada Lovelace"}],
                    "content": [
                        {
                            "attachment": {
                                "contentType": "text/plain; charset=utf-8",
                                "data": base64.b64encode(note_text.encode("utf-8")).decode("ascii"),
                            }
                        }
                    ],
                    "context": {"encounter": [{"reference": "urn:uuid:enc-1"}]},
                }
            },
        ],
    }


def test_fhir_parser_extracts_summary_encounter_chronology_and_notes(tmp_path: Path):
    path = tmp_path / "Jane_Doe_patient-1.json"
    path.write_text(json.dumps(_sample_bundle()), encoding="utf-8")
    parser = FhirParser()
    assert parser.can_parse(str(path)) is True
    result = parser.parse(str(path))
    assert result.tables == []
    assert result.metadata["kind"] == "fhir_bundle"
    assert result.metadata["patient_name"] == "Jane Doe"
    assert result.metadata["note_count"] == 1
    assert result.metadata["encounter_count"] == 1

    sections = {block.section_header: block for block in result.blocks}
    summary = next(text for header, text in ((b.section_header, b.text) for b in result.blocks) if header.startswith("FHIR Patient Summary"))
    assert "Jane Doe" in summary
    assert "Essential hypertension (disorder)" in summary
    assert "lisinopril 10 MG Oral Tablet" in summary
    encounter = next(b for b in result.blocks if b.metadata.get("kind") == "fhir_encounter")
    assert "Class: ambulatory (AMB)" in encounter.text
    assert "Diagnoses (1):" in encounter.text
    assert "Systolic Blood Pressure" in encounter.text
    assert "128 mm[Hg]" in encounter.text
    note = next(b for b in result.blocks if b.metadata.get("kind") == "fhir_clinical_note")
    assert "Chest discomfort on exertion." in note.text
    assert "History and physical note" in note.section_header
    assert "Dr. Ada Lovelace" in note.text
    assert all(header for header in sections)


def test_chunk_split_handles_long_single_paragraph_fhir_blocks():
    from backend.ingestion.indexer import _approx_tokens, split_text_blocks

    text = "\n".join(
        f"- Observation 2026-01-{(i % 28) + 1:02d}: Systolic Blood Pressure (8480-6) = {110 + (i % 30)} mm[Hg] [vital-signs]"
        for i in range(300)
    )
    chunks = split_text_blocks(text, max_tokens=200, overlap_tokens=40)
    assert len(chunks) > 1
    assert all(_approx_tokens(chunk) <= 320 for chunk in chunks)
    assert all(chunk.strip() for chunk in chunks)


def test_fhir_parser_ignores_generic_json(tmp_path: Path):
    path = tmp_path / "plain.json"
    path.write_text(json.dumps({"name": "Jane", "items": [{"a": 1}]}), encoding="utf-8")
    assert FhirParser().can_parse(str(path)) is False


def test_ingest_fhir_bundle_indexes_clean_blocks_without_creating_noisy_table(tmp_path: Path):
    from backend.ingestion.service import ingest_file
    from backend.storage.duckdb_store import get_duckdb_connection, init_duckdb
    from backend.storage.lancedb_store import connect_lancedb, init_lancedb
    from backend.storage.sqlite_store import init_sqlite

    root = tmp_path / "records"
    root.mkdir()
    path = root / "Jane_Doe_patient-1.json"
    path.write_text(json.dumps(_sample_bundle()), encoding="utf-8")
    sqlite_path = tmp_path / "state.db"
    duck_path = tmp_path / "tabular.duckdb"
    lance_dir = tmp_path / "lancedb"
    init_sqlite(sqlite_path)
    init_duckdb(duck_path)
    init_lancedb(lance_dir)

    result = ingest_file(
        path,
        sqlite_path=sqlite_path,
        lancedb_dir=lance_dir,
        duckdb_path=duck_path,
        watched_roots=[str(root)],
    )
    assert result["status"] in {"indexed", "warning"}, result
    assert result["tables"] == 0

    dconn = get_duckdb_connection(duck_path)
    try:
        assert dconn.execute("SELECT COUNT(*) FROM tabular_files").fetchone()[0] == 0
    finally:
        dconn.close()

    db = connect_lancedb(lance_dir)
    rows = db.open_table("chunks").to_pandas()
    texts = "\n".join(rows["text"].astype(str).tolist())
    assert "Chest discomfort on exertion." in texts
    assert "Systolic Blood Pressure" in texts
    assert "Essential hypertension (disorder)" in texts
