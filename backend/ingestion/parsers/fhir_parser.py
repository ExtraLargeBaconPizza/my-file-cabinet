from __future__ import annotations

import base64
import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .base import BaseParser, ParseBlock, ParseResult


_BUNDLE_RE = re.compile(r'"resourceType"\s*:\s*"Bundle"')
_ENCOUNTER_CLASS = {
    "AMB": "ambulatory",
    "EMER": "emergency",
    "IMP": "inpatient",
    "OBSENC": "outpatient",
    "SS": "short stay",
    "ACUTE": "acute inpatient",
    "NONAC": "non-acute inpatient",
    "HH": "home health",
    "VR": "virtual",
}


def _concept_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        for item in value:
            text = _concept_text(item)
            if text:
                return text
        return ""
    if not isinstance(value, dict):
        return ""
    direct = str(value.get("text") or "").strip()
    if direct:
        return direct
    coding = value.get("coding")
    if isinstance(coding, dict):
        coding = [coding]
    if isinstance(coding, list):
        for item in coding:
            if not isinstance(item, dict):
                continue
            for key in ("display", "code", "value"):
                text = str(item.get(key) or "").strip()
                if text:
                    return text
    for key in ("display", "code", "value", "unit"):
        text = str(value.get(key) or "").strip()
        if text:
            return text
    return ""


def _concept_code(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    coding = value.get("coding")
    if isinstance(coding, dict):
        coding = [coding]
    if isinstance(coding, list):
        for item in coding:
            if isinstance(item, dict) and str(item.get("code") or "").strip():
                return str(item.get("code")).strip()
    return str(value.get("code") or "").strip()


def _reference_id(value: Any) -> str:
    ref = ""
    if isinstance(value, dict):
        ref = str(value.get("reference") or "").strip()
    elif isinstance(value, str):
        ref = value.strip()
    if not ref:
        return ""
    if ref.startswith("urn:uuid:"):
        return ref[len("urn:uuid:"):]
    if ref.startswith("#"):
        return ref[1:]
    return ref.rstrip("/").split("/")[-1]


def _reference_display(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    display = str(value.get("display") or "").strip()
    if display:
        return display
    ref = str(value.get("reference") or "").strip()
    if "|" in ref:
        return ref.split("|")[-1]
    return ""


def _human_name(patient: dict[str, Any]) -> str:
    names = patient.get("name") or []
    if isinstance(names, dict):
        names = [names]
    ordered = [n for n in names if isinstance(n, dict)]
    ordered.sort(key=lambda n: 0 if str(n.get("use") or "").lower() == "official" else 1)
    for name in ordered:
        given = name.get("given") or []
        if isinstance(given, str):
            given = [given]
        parts = [str(x).strip() for x in given if str(x).strip()]
        family = str(name.get("family") or "").strip()
        if family:
            parts.append(family)
        text = " ".join(parts).strip() or str(name.get("text") or "").strip()
        if text:
            return text
    return str(patient.get("id") or "Unknown Patient")


def _clean_text(text: str) -> str:
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).rstrip() for line in text.splitlines()]
    out: list[str] = []
    blank = 0
    for line in lines:
        if not line.strip():
            blank += 1
            if blank <= 2:
                out.append("")
            continue
        blank = 0
        out.append(line.strip())
    return "\n".join(out).strip()


def _strip_html(text: str) -> str:
    text = re.sub(r"<(?:br|/p|/div|/li|/tr|/h[1-6])[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text)


def _decode_attachment(attachment: Any) -> str:
    if not isinstance(attachment, dict):
        return ""
    data = attachment.get("data")
    if not isinstance(data, str) or not data.strip():
        return ""
    try:
        raw = base64.b64decode(data, validate=False)
    except Exception:
        return ""
    content_type = str(attachment.get("contentType") or "").lower()
    decoded = raw.decode("utf-8", errors="replace").replace("\x00", "")
    if "html" in content_type or re.search(r"<html|<body|<div|<p\b", decoded, re.IGNORECASE):
        decoded = _strip_html(decoded)
    return _clean_text(decoded)


def _date_value(resource: dict[str, Any]) -> str:
    for key in (
        "effectiveDateTime",
        "authoredOn",
        "occurrenceDateTime",
        "recordedDate",
        "onsetDateTime",
        "date",
        "issued",
    ):
        value = str(resource.get(key) or "").strip()
        if value:
            return value
    period = resource.get("period")
    if isinstance(period, dict):
        value = str(period.get("start") or period.get("end") or "").strip()
        if value:
            return value
    performed = resource.get("performedPeriod")
    if isinstance(performed, dict):
        value = str(performed.get("start") or performed.get("end") or "").strip()
        if value:
            return value
    return ""


def _observation_value(resource: dict[str, Any]) -> str:
    quantity = resource.get("valueQuantity")
    if isinstance(quantity, dict):
        value = quantity.get("value")
        unit = quantity.get("unit") or quantity.get("code") or ""
        if value is not None:
            text = str(value)
            return f"{text} {unit}".strip()
    for key in ("valueString", "valueCodeableConcept", "valueBoolean", "valueInteger", "valueDateTime"):
        value = resource.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, dict):
            text = _concept_text(value)
            if text:
                return text
        text = str(value).strip()
        if text:
            return text
    components = resource.get("component") or []
    parts: list[str] = []
    for comp in components if isinstance(components, list) else []:
        if not isinstance(comp, dict):
            continue
        label = _concept_text(comp.get("code"))
        val = _observation_value(comp)
        if val:
            parts.append(f"{label}={val}" if label else val)
    return "; ".join(parts)


def _condition_status(resource: dict[str, Any]) -> str:
    status = _concept_text(resource.get("clinicalStatus"))
    verification = _concept_text(resource.get("verificationStatus"))
    parts = [p for p in (status, verification) if p]
    return "/".join(parts)


def _encounter_class(resource: dict[str, Any]) -> str:
    klass = resource.get("class")
    if not isinstance(klass, dict):
        return ""
    code = str(klass.get("code") or "").strip()
    display = str(klass.get("display") or "").strip()
    mapped = _ENCOUNTER_CLASS.get(code.upper(), "")
    label = mapped or display or code
    if code and label and label != code:
        return f"{label} ({code})"
    return label or code


class FhirParser(BaseParser):
    extensions = (".json",)

    def can_parse(self, path: str) -> bool:
        if not str(path).lower().endswith(".json"):
            return False
        try:
            with open(path, "rb") as fh:
                head = fh.read(8192)
        except Exception:
            return False
        text = head.decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n")
        return bool(_BUNDLE_RE.search(text))

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        p = Path(path)
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            return ParseResult(
                blocks=[ParseBlock(text=f"Could not parse FHIR JSON {p.name}: {exc}", section_header=f"FHIR: {p.name}")],
                warning=f"FHIR JSON parse failed for {p.name}: {exc}",
            )
        if not isinstance(data, dict) or str(data.get("resourceType") or "") != "Bundle":
            return ParseResult(
                blocks=[ParseBlock(text=f"Unsupported FHIR JSON shape in {p.name}", section_header=f"FHIR: {p.name}")],
                warning=f"Unsupported FHIR JSON shape in {p.name}",
            )
        resources: list[dict[str, Any]] = []
        for entry in data.get("entry") or []:
            if not isinstance(entry, dict):
                continue
            resource = entry.get("resource")
            if isinstance(resource, dict):
                resources.append(resource)
        return self._parse_resources(resources, source_name=p.name)

    def _parse_resources(self, resources: list[dict[str, Any]], *, source_name: str) -> ParseResult:
        blocks: list[ParseBlock] = []
        patients = [r for r in resources if r.get("resourceType") == "Patient"]
        patient = patients[0] if patients else {}
        patient_id = str(patient.get("id") or "").strip()
        patient_name = _human_name(patient) if patient else "Unknown Patient"
        patient_label = f"{patient_name} ({patient_id})" if patient_id else patient_name

        encounters = [r for r in resources if r.get("resourceType") == "Encounter"]
        encounter_by_id = {str(r.get("id")): r for r in encounters if r.get("id")}
        related_by_encounter: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        unlinked: dict[str, list[dict[str, Any]]] = defaultdict(list)

        encounter_link_types = {
            "Condition",
            "MedicationRequest",
            "MedicationAdministration",
            "Observation",
            "Procedure",
            "DiagnosticReport",
            "Immunization",
            "CarePlan",
            "Device",
            "SupplyDelivery",
            "ImagingStudy",
        }
        for resource in resources:
            rtype = str(resource.get("resourceType") or "")
            if rtype not in encounter_link_types:
                continue
            enc_id = _reference_id(resource.get("encounter"))
            if not enc_id and rtype == "Observation":
                enc_id = _reference_id(resource.get("context"))
            if enc_id:
                related_by_encounter[enc_id].append((rtype, resource))
            else:
                unlinked[rtype].append(resource)

        notes = [r for r in resources if r.get("resourceType") == "DocumentReference"]
        note_by_encounter: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for note in notes:
            context = note.get("context")
            references: list[Any] = []
            if isinstance(context, dict):
                encounter_refs = context.get("encounter")
                if isinstance(encounter_refs, list):
                    references = encounter_refs
                elif encounter_refs is not None:
                    references = [encounter_refs]
            linked = False
            for ref in references:
                enc_id = _reference_id(ref)
                if enc_id:
                    note_by_encounter[enc_id].append(note)
                    linked = True
            if not linked:
                unlinked["DocumentReference"].append(note)

        allergies = [r for r in resources if r.get("resourceType") == "AllergyIntolerance"]
        active_conditions = [
            r
            for r in resources
            if r.get("resourceType") == "Condition" and not str(r.get("abatementDateTime") or "").strip()
        ]
        if not active_conditions:
            active_conditions = [r for r in resources if r.get("resourceType") == "Condition"]
        active_meds = [
            r
            for r in resources
            if r.get("resourceType") == "MedicationRequest"
            and str(r.get("status") or "").lower() in {"active", "on-hold", "intended", "unknown", ""}
        ]
        care_plans = [r for r in resources if r.get("resourceType") == "CarePlan"]

        blocks.append(
            ParseBlock(
                text=self._patient_summary_text(
                    patient=patient,
                    patient_label=patient_label,
                    patient_id=patient_id,
                    allergies=allergies,
                    active_conditions=active_conditions,
                    active_meds=active_meds,
                    care_plans=care_plans,
                    encounters=encounters,
                    related_by_encounter=related_by_encounter,
                ),
                section_header=f"FHIR Patient Summary: {patient_name}",
                metadata={"kind": "fhir_patient_summary", "patient_id": patient_id, "source_file": source_name},
            )
        )

        for encounter in sorted(encounters, key=lambda r: (str((r.get("period") or {}).get("start") or ""), str(r.get("id") or ""))):
            enc_id = str(encounter.get("id") or "").strip()
            blocks.append(
                ParseBlock(
                    text=self._encounter_text(
                        encounter=encounter,
                        encounter_id=enc_id,
                        patient_label=patient_label,
                        patient_id=patient_id,
                        related=related_by_encounter.get(enc_id, []),
                        notes=note_by_encounter.get(enc_id, []),
                    ),
                    section_header=f"FHIR Encounter {self._encounter_date(encounter)}: {self._encounter_type(encounter)}",
                    metadata={
                        "kind": "fhir_encounter",
                        "encounter_id": enc_id,
                        "patient_id": patient_id,
                        "date": str((encounter.get("period") or {}).get("start") or ""),
                    },
                )
            )

        for note in sorted(notes, key=lambda r: (str(r.get("date") or ""), str(r.get("id") or ""))):
            note_text = self._note_text(note, patient_label=patient_label, patient_id=patient_id)
            if not note_text:
                continue
            note_date = str(note.get("date") or "")[:10]
            note_type = _concept_text(note.get("type")) or "Clinical Note"
            blocks.append(
                ParseBlock(
                    text=note_text,
                    section_header=f"FHIR Clinical Note {note_date}: {note_type}",
                    metadata={"kind": "fhir_clinical_note", "patient_id": patient_id, "date": str(note.get("date") or "")},
                )
            )

        for rtype in sorted(unlinked):
            items = unlinked[rtype]
            if not items:
                continue
            lines = [f"FHIR {rtype} records for {patient_label}:"]
            for item in sorted(items, key=lambda r: (_date_value(r), str(r.get("id") or ""))):
                line = self._resource_line(rtype, item)
                if line:
                    lines.append(f"- {line}")
            if len(lines) > 1:
                blocks.append(
                    ParseBlock(
                        text="\n".join(lines),
                        section_header=f"FHIR {rtype}: {patient_name}",
                        metadata={"kind": "fhir_unlinked", "resource_type": rtype, "patient_id": patient_id},
                    )
                )

        metadata = {
            "kind": "fhir_bundle",
            "patient_id": patient_id,
            "patient_name": patient_name,
            "resource_count": len(resources),
            "note_count": len(notes),
            "encounter_count": len(encounters),
            "source_file": source_name,
        }
        return ParseResult(blocks=blocks, metadata=metadata)

    def _patient_summary_text(
        self,
        *,
        patient: dict[str, Any],
        patient_label: str,
        patient_id: str,
        allergies: list[dict[str, Any]],
        active_conditions: list[dict[str, Any]],
        active_meds: list[dict[str, Any]],
        care_plans: list[dict[str, Any]],
        encounters: list[dict[str, Any]],
        related_by_encounter: dict[str, list[tuple[str, dict[str, Any]]]],
    ) -> str:
        lines = ["FHIR Patient Summary", f"Patient: {patient_label}"]
        if patient_id:
            lines.append(f"Patient ID: {patient_id}")
        gender = str(patient.get("gender") or "").strip()
        if gender:
            lines.append(f"Gender: {gender}")
        birth = str(patient.get("birthDate") or "").strip()
        if birth:
            lines.append(f"Birth date: {birth}")
        deceased = patient.get("deceasedDateTime") or patient.get("deceasedBoolean")
        if deceased is True:
            lines.append("Deceased: yes")
        elif isinstance(deceased, str) and deceased:
            lines.append(f"Deceased: yes ({deceased[:10]})")
        elif deceased is False:
            lines.append("Deceased: no")
        marital = _concept_text(patient.get("maritalStatus"))
        if marital:
            lines.append(f"Marital status: {marital}")
        addresses = patient.get("address") or []
        if isinstance(addresses, dict):
            addresses = [addresses]
        for address in addresses[:2]:
            if not isinstance(address, dict):
                continue
            parts = []
            for key in ("line", "city", "state", "postalCode", "country"):
                value = address.get(key)
                if isinstance(value, list):
                    parts.extend(str(x).strip() for x in value if str(x).strip())
                elif str(value or "").strip():
                    parts.append(str(value).strip())
            if parts:
                lines.append("Address: " + ", ".join(dict.fromkeys(parts)))
                break
        telecoms = patient.get("telecom") or []
        if isinstance(telecoms, dict):
            telecoms = [telecoms]
        contacts = [str(t.get("value") or "").strip() for t in telecoms if isinstance(t, dict) and str(t.get("value") or "").strip()]
        if contacts:
            lines.append("Contact: " + ", ".join(contacts[:4]))
        identifiers = patient.get("identifier") or []
        if isinstance(identifiers, dict):
            identifiers = [identifiers]
        id_values = [str(i.get("value") or "").strip() for i in identifiers if isinstance(i, dict) and str(i.get("value") or "").strip()]
        if id_values:
            lines.append("Identifiers: " + ", ".join(id_values[:6]))

        lines.append(f"Allergies documented: {len(allergies)}")
        for allergy in allergies[:20]:
            text = _concept_text(allergy.get("code")) or "Allergy"
            reaction = ", ".join(
                _concept_text(r.get("manifestation")) for r in (allergy.get("reaction") or []) if isinstance(r, dict)
            )
            suffix = f" - reaction: {reaction}" if reaction else ""
            lines.append(f"- Allergy: {text}{suffix}")
        if not allergies:
            lines.append("- No AllergyIntolerance resources recorded")

        lines.append(f"Active conditions: {len(active_conditions)}")
        for cond in sorted(active_conditions, key=lambda r: (_date_value(r), _concept_text(r.get("code"))))[:40]:
            text = _concept_text(cond.get("code")) or "Condition"
            code = _concept_code(cond.get("code"))
            onset = str(cond.get("onsetDateTime") or cond.get("recordedDate") or "")[:10]
            status = _condition_status(cond)
            bits = [f"{text}" + (f" ({code})" if code else "")]
            if onset:
                bits.append(f"onset {onset}")
            if status:
                bits.append(status)
            lines.append("- " + ", ".join(bits))

        lines.append(f"Active medications: {len(active_meds)}")
        for med in sorted(active_meds, key=lambda r: (str(r.get("authoredOn") or ""), _concept_text(r.get("medicationCodeableConcept"))))[:40]:
            text = _concept_text(med.get("medicationCodeableConcept")) or "Medication"
            authored = str(med.get("authoredOn") or "")[:10]
            status = str(med.get("status") or "").strip()
            lines.append(f"- {text}" + (f" (started {authored})" if authored else "") + (f" [{status}]" if status else ""))
        if not active_meds:
            lines.append("- No active MedicationRequest resources recorded")

        lines.append(f"Care plans: {len(care_plans)}")
        for plan in sorted(care_plans, key=lambda r: _date_value(r))[:20]:
            text = _concept_text(plan.get("category")) or "Care plan"
            status = str(plan.get("status") or "").strip()
            period = plan.get("period") if isinstance(plan.get("period"), dict) else {}
            start = str(period.get("start") or "")[:10]
            lines.append(f"- {text}" + (f" (start {start})" if start else "") + (f" [{status}]" if status else ""))

        recent = sorted(encounters, key=lambda r: (str((r.get("period") or {}).get("start") or ""), str(r.get("id") or "")), reverse=True)[:10]
        lines.append(f"Recent encounters (latest {len(recent)} of {len(encounters)}):")
        for encounter in recent:
            start = self._encounter_date(encounter)
            klass = _encounter_class(encounter)
            etype = self._encounter_type(encounter)
            reason = _concept_text(encounter.get("reasonCode"))
            bits = [start, klass, etype]
            if reason:
                bits.append(f"reason: {reason}")
            lines.append("- " + " | ".join(b for b in bits if b))
        if not encounters:
            lines.append("- No Encounter resources recorded")
        return "\n".join(lines)

    def _encounter_date(self, encounter: dict[str, Any]) -> str:
        period = encounter.get("period") if isinstance(encounter.get("period"), dict) else {}
        start = str(period.get("start") or period.get("end") or "").strip()
        return start[:10] if start else ""

    def _encounter_type(self, encounter: dict[str, Any]) -> str:
        text = _concept_text(encounter.get("type"))
        code = _concept_code(encounter.get("type"))
        if text and code and code not in text:
            return f"{text} ({code})"
        return text or code or "Encounter"

    def _encounter_text(
        self,
        *,
        encounter: dict[str, Any],
        encounter_id: str,
        patient_label: str,
        patient_id: str,
        related: list[tuple[str, dict[str, Any]]],
        notes: list[dict[str, Any]],
    ) -> str:
        period = encounter.get("period") if isinstance(encounter.get("period"), dict) else {}
        start = str(period.get("start") or "").strip()
        stop = str(period.get("stop") or period.get("end") or "").strip()
        lines = [
            "FHIR Encounter",
            f"Patient: {patient_label}",
            f"Encounter ID: {encounter_id}",
            f"Date: {start[:10]}" + (f" to {stop[:10]}" if stop else ""),
            f"Class: {_encounter_class(encounter) or 'unknown'}",
            f"Type: {self._encounter_type(encounter)}",
        ]
        status = str(encounter.get("status") or "").strip()
        if status:
            lines.append(f"Status: {status}")
        period_text = ""
        if start or stop:
            period_text = f"{start}" + (f" to {stop}" if stop else "")
            lines.append(f"Period: {period_text}")
        reason = _concept_text(encounter.get("reasonCode"))
        if reason:
            lines.append(f"Reason: {reason}")
        participants = []
        for participant in encounter.get("participant") or []:
            if not isinstance(participant, dict):
                continue
            label = _reference_display(participant.get("individual"))
            if label:
                participants.append(label)
        if participants:
            lines.append("Provider: " + ", ".join(dict.fromkeys(participants)))
        provider = _reference_display(encounter.get("serviceProvider"))
        if provider:
            lines.append(f"Organization: {provider}")
        locations = []
        for loc in encounter.get("location") or []:
            if isinstance(loc, dict):
                label = _reference_display(loc.get("location"))
                if label:
                    locations.append(label)
        if locations:
            lines.append("Location: " + ", ".join(dict.fromkeys(locations)))

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rtype, resource in related:
            grouped[rtype].append(resource)

        if grouped.get("Condition"):
            lines.append(f"Diagnoses ({len(grouped['Condition'])}):")
            for cond in sorted(grouped["Condition"], key=lambda r: (_date_value(r), _concept_text(r.get("code")))):
                lines.append(f"- {self._resource_line('Condition', cond)}")
        if grouped.get("MedicationRequest"):
            lines.append(f"Medications ({len(grouped['MedicationRequest'])}):")
            for med in sorted(grouped["MedicationRequest"], key=lambda r: (str(r.get("authoredOn") or ""), _concept_text(r.get("medicationCodeableConcept")))):
                lines.append(f"- {self._resource_line('MedicationRequest', med)}")
        if grouped.get("Observation"):
            lines.append(f"Observations ({len(grouped['Observation'])}):")
            for obs in sorted(grouped["Observation"], key=lambda r: (_date_value(r), _concept_text(r.get("code")))):
                lines.append(f"- {self._resource_line('Observation', obs)}")
        if grouped.get("Procedure"):
            lines.append(f"Procedures ({len(grouped['Procedure'])}):")
            for proc in sorted(grouped["Procedure"], key=lambda r: (_date_value(r), _concept_text(r.get("code")))):
                lines.append(f"- {self._resource_line('Procedure', proc)}")
        if grouped.get("DiagnosticReport"):
            lines.append(f"Diagnostic reports ({len(grouped['DiagnosticReport'])}):")
            for report in sorted(grouped["DiagnosticReport"], key=lambda r: (_date_value(r), _concept_text(r.get("code")))):
                lines.append(f"- {self._resource_line('DiagnosticReport', report)}")
        if grouped.get("Immunization"):
            lines.append(f"Immunizations ({len(grouped['Immunization'])}):")
            for imm in sorted(grouped["Immunization"], key=lambda r: _date_value(r)):
                lines.append(f"- {self._resource_line('Immunization', imm)}")
        if grouped.get("CarePlan"):
            lines.append(f"Care plans ({len(grouped['CarePlan'])}):")
            for plan in sorted(grouped["CarePlan"], key=lambda r: _date_value(r)):
                lines.append(f"- {self._resource_line('CarePlan', plan)}")
        for rtype in ("MedicationAdministration", "Device", "SupplyDelivery", "ImagingStudy"):
            if grouped.get(rtype):
                lines.append(f"{rtype} ({len(grouped[rtype])}):")
                for item in sorted(grouped[rtype], key=lambda r: (_date_value(r), str(r.get("id") or ""))):
                    lines.append(f"- {self._resource_line(rtype, item)}")
        if notes:
            lines.append(f"Clinical notes ({len(notes)}):")
            for note in sorted(notes, key=lambda r: str(r.get("date") or "")):
                note_date = str(note.get("date") or "")[:10]
                note_type = _concept_text(note.get("type")) or "Clinical Note"
                lines.append(f"- {note_date}: {note_type}")
        return "\n".join(lines)

    def _note_text(self, note: dict[str, Any], *, patient_label: str, patient_id: str) -> str:
        date = str(note.get("date") or "").strip()
        note_type = _concept_text(note.get("type")) or "Clinical Note"
        status = str(note.get("status") or "").strip()
        authors = []
        for author in note.get("author") or []:
            if isinstance(author, dict):
                label = _reference_display(author)
                if label:
                    authors.append(label)
        custodian = _reference_display(note.get("custodian"))
        bodies: list[str] = []
        for content in note.get("content") or []:
            if not isinstance(content, dict):
                continue
            text = _decode_attachment(content.get("attachment"))
            if text:
                bodies.append(text)
        if not bodies:
            return ""
        lines = [
            f"FHIR Clinical Note: {note_type}",
            f"Patient: {patient_label}",
            f"Patient ID: {patient_id}",
            f"Date: {date}",
        ]
        if status:
            lines.append(f"Status: {status}")
        if authors:
            lines.append("Author: " + ", ".join(dict.fromkeys(authors)))
        if custodian:
            lines.append(f"Custodian: {custodian}")
        body = _clean_text("\n\n".join(bodies))
        if body:
            lines.append("")
            lines.append(body)
        return "\n".join(lines).strip()

    def _resource_line(self, rtype: str, resource: dict[str, Any]) -> str:
        date = _date_value(resource)[:10]
        if rtype == "Condition":
            text = _concept_text(resource.get("code")) or "Condition"
            code = _concept_code(resource.get("code"))
            status = _condition_status(resource)
            onset = str(resource.get("onsetDateTime") or resource.get("recordedDate") or "")[:10]
            stop = str(resource.get("abatementDateTime") or "")[:10]
            bits = [text + (f" ({code})" if code else "")]
            if onset:
                bits.append(f"start {onset}")
            if stop:
                bits.append(f"stop {stop}")
            if status:
                bits.append(status)
            return ", ".join(bits)
        if rtype in {"MedicationRequest", "MedicationAdministration"}:
            concept = resource.get("medicationCodeableConcept") or resource.get("medicationReference")
            text = _concept_text(concept) or "Medication"
            authored = str(resource.get("authoredOn") or resource.get("effectiveDateTime") or "")[:10]
            status = str(resource.get("status") or "").strip()
            dosage = ""
            instructions = resource.get("dosageInstruction")
            if isinstance(instructions, list) and instructions:
                dosage = _concept_text(instructions[0]) or str((instructions[0] or {}).get("text") or "")
            elif isinstance(instructions, dict):
                dosage = _concept_text(instructions) or str(instructions.get("text") or "")
            bits = [text]
            if authored:
                bits.append(f"date {authored}")
            if status:
                bits.append(status)
            if dosage:
                bits.append(dosage)
            return ", ".join(b for b in bits if b)
        if rtype == "Observation":
            text = _concept_text(resource.get("code")) or "Observation"
            code = _concept_code(resource.get("code"))
            value = _observation_value(resource)
            category = _concept_text(resource.get("category"))
            bits = [f"{date} {text}" + (f" ({code})" if code else "")]
            if value:
                bits.append(f"= {value}")
            if category:
                bits.append(f"[{category}]")
            return " ".join(bits)
        if rtype == "Procedure":
            text = _concept_text(resource.get("code")) or "Procedure"
            code = _concept_code(resource.get("code"))
            return f"{date} {text}" + (f" ({code})" if code else "")
        if rtype == "DiagnosticReport":
            text = _concept_text(resource.get("code")) or "Diagnostic report"
            status = str(resource.get("status") or "").strip()
            return f"{date} {text}" + (f" [{status}]" if status else "")
        if rtype == "Immunization":
            text = _concept_text(resource.get("vaccineCode")) or "Immunization"
            status = str(resource.get("status") or "").strip()
            return f"{date} {text}" + (f" [{status}]" if status else "")
        if rtype == "CarePlan":
            text = _concept_text(resource.get("category")) or "Care plan"
            status = str(resource.get("status") or "").strip()
            period = resource.get("period") if isinstance(resource.get("period"), dict) else {}
            start = str(period.get("start") or "")[:10]
            return f"{text}" + (f" start {start}" if start else "") + (f" [{status}]" if status else "")
        if rtype == "Device":
            text = _concept_text(resource.get("type")) or "Device"
            return f"{date} {text}" if date else text
        if rtype == "SupplyDelivery":
            text = _concept_text(resource.get("type")) or "Supply delivery"
            return f"{date} {text}" if date else text
        if rtype == "ImagingStudy":
            text = _concept_text(resource.get("description")) or "Imaging study"
            return f"{date} {text}" if date else text
        if rtype == "AllergyIntolerance":
            text = _concept_text(resource.get("code")) or "Allergy"
            return f"{date} {text}" if date else text
        if rtype == "DocumentReference":
            note_type = _concept_text(resource.get("type")) or "Clinical Note"
            return f"{date} {note_type}" if date else note_type
        return f"{rtype} {resource.get('id') or ''}".strip()
