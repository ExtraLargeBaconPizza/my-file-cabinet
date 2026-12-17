from __future__ import annotations

import email
import mailbox
import tarfile
import zipfile
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any

from .base import BaseParser, ParseBlock, ParseResult


MAX_ARCHIVE_FILES = 200
MAX_ARCHIVE_TOTAL_BYTES = 500 * 1024 * 1024
MAX_ARCHIVE_FILE_BYTES = 100 * 1024 * 1024


class ContainerParser(BaseParser):
    extensions = (".eml", ".msg", ".mbox", ".pst", ".zip", ".7z", ".tar", ".gz", ".tgz", ".tar.gz")

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        p = Path(path)
        name = p.name.lower()
        if name.endswith(".eml"):
            return self._parse_eml_bytes(p.read_bytes(), source_name=p.name)
        if name.endswith(".msg"):
            return self._parse_msg(p)
        if name.endswith(".mbox"):
            return self._parse_mbox(p)
        if name.endswith(".pst"):
            return ParseResult(blocks=[ParseBlock(text=f"PST archive detected: {p.name}. PST parsing is best-effort and not fully supported in this build.", section_header="Email Archive")], warning=f"PST support is limited for {p.name}; export to .mbox or .eml for full indexing.")
        if name.endswith('.7z'):
            return self._parse_7z(p)
        if name.endswith(('.zip', '.tar', '.gz', '.tgz', '.tar.gz')):
            return self._parse_archive(p)
        return ParseResult(blocks=[ParseBlock(text=f"Unsupported container: {p.name}")], warning=f"Unsupported container {p.name}")

    def _parse_eml_bytes(self, data: bytes, source_name: str) -> ParseResult:
        msg = BytesParser(policy=policy.default).parsebytes(data)
        headers = []
        for k in ["From", "To", "Cc", "Bcc", "Date", "Subject"]:
            v = msg.get(k)
            if v:
                headers.append(f"{k}: {v}")
        body_parts = []
        attachment_names = []
        extracted_files: list[dict[str, Any]] = []
        if msg.is_multipart():
            for part in msg.walk():
                filename = part.get_filename()
                cdisp = (part.get_content_disposition() or "").lower()
                if filename:
                    attachment_names.append(filename)
                    payload = part.get_payload(decode=True) or b""
                    extracted_files.append({"name": filename, "size": len(payload), "data": payload})
                    continue
                if cdisp == "attachment":
                    payload = part.get_payload(decode=True) or b""
                    aname = filename or "attachment.bin"
                    attachment_names.append(aname)
                    extracted_files.append({"name": aname, "size": len(payload), "data": payload})
                    continue
                if part.get_content_type() == "text/plain":
                    try:
                        body_parts.append(part.get_content())
                    except Exception:
                        payload = part.get_payload(decode=True) or b""
                        body_parts.append(payload.decode("utf-8", errors="ignore"))
        else:
            try:
                body_parts.append(msg.get_content())
            except Exception:
                payload = msg.get_payload(decode=True) or b""
                body_parts.append(payload.decode("utf-8", errors="ignore"))
        text = "\n".join(headers) + "\n\n" + "\n".join(p for p in body_parts if p).strip()
        if attachment_names:
            text += "\n\nAttachments:\n" + "\n".join(f"- {a}" for a in attachment_names)
        return ParseResult(
            blocks=[ParseBlock(text=text.strip(), section_header=f"Email: {msg.get('Subject','(no subject)')}", metadata={"attachments": attachment_names, "container_source": source_name})],
            metadata={"attachments": attachment_names, "extracted_files": extracted_files},
        )

    def _parse_msg(self, p: Path) -> ParseResult:
        try:
            import extract_msg  # type: ignore
            m = extract_msg.Message(str(p))
            m.process()
            lines = []
            for label, val in [("From", m.sender), ("To", m.to), ("Cc", m.cc), ("Date", m.date), ("Subject", m.subject)]:
                if val:
                    lines.append(f"{label}: {val}")
            body = m.body or ""
            atts = []
            extracted_files = []
            for a in (m.attachments or []):
                name = a.longFilename or a.shortFilename or "attachment.bin"
                atts.append(name)
                data = getattr(a, "data", None)
                if data is None:
                    data = b""
                extracted_files.append({"name": name, "size": len(data), "data": data})
            text = "\n".join(lines) + "\n\n" + body
            if atts:
                text += "\n\nAttachments:\n" + "\n".join(f"- {a}" for a in atts)
            return ParseResult(blocks=[ParseBlock(text=text.strip(), section_header=f"Email: {m.subject or p.name}", metadata={"attachments": atts})], metadata={"attachments": atts, "extracted_files": extracted_files})
        except Exception as e:
            return ParseResult(blocks=[ParseBlock(text=f"Could not parse MSG file {p.name}: {e}")], warning=f"MSG parse failed for {p.name}: {e}")

    def _parse_mbox(self, p: Path) -> ParseResult:
        blocks = []
        extracted_files = []
        mbox = mailbox.mbox(str(p))
        for i, msg in enumerate(mbox):
            if i >= 200:
                break
            payload = msg.as_bytes()
            res = self._parse_eml_bytes(payload, source_name=f"{p.name}::message_{i+1}")
            blocks.extend(res.blocks)
            extracted_files.extend((res.metadata or {}).get("extracted_files", []))
        if not blocks:
            blocks = [ParseBlock(text=f"Empty mbox: {p.name}")]
        return ParseResult(blocks=blocks, metadata={"extracted_files": extracted_files})

    def _parse_archive(self, p: Path) -> ParseResult:
        name = p.name.lower()
        entries = []
        total = 0
        if name.endswith('.zip'):
            with zipfile.ZipFile(p) as z:
                for info in z.infolist():
                    if info.is_dir():
                        continue
                    if len(entries) >= MAX_ARCHIVE_FILES:
                        entries.append({"name": info.filename, "skipped": "archive file count limit"})
                        break
                    # zip bomb guard: compression ratio and absolute size
                    comp = info.compress_size or 1
                    ratio = (info.file_size or 0) / comp
                    if info.file_size > MAX_ARCHIVE_FILE_BYTES or ratio > 100:
                        entries.append({"name": info.filename, "skipped": "file too large or suspicious compression ratio"})
                        continue
                    total += info.file_size
                    if total > MAX_ARCHIVE_TOTAL_BYTES:
                        entries.append({"name": info.filename, "skipped": "archive size limit"})
                        break
                    data = z.read(info.filename)
                    entries.append({"name": info.filename, "size": len(data), "data": data})
        elif name.endswith('.7z'):
            return self._parse_7z(p)
        else:
            mode = 'r:gz' if name.endswith(('.tgz', '.tar.gz')) else ('r:gz' if name.endswith('.gz') and not name.endswith('.tar.gz') else 'r:tar')
            # handle plain .gz single file
            if name.endswith('.gz') and not name.endswith('.tar.gz'):
                import gzip
                data = gzip.open(p, 'rb').read(MAX_ARCHIVE_FILE_BYTES + 1)
                if len(data) > MAX_ARCHIVE_FILE_BYTES:
                    return ParseResult(blocks=[ParseBlock(text=f"Archive {p.name} exceeds size guard")], warning=f"Archive {p.name} skipped: too large")
                inner_name = p.name[:-3] or 'content'
                entries = [{"name": inner_name, "size": len(data), "data": data}]
            else:
                with tarfile.open(p, mode) as t:
                    for m in t.getmembers():
                        if not m.isfile():
                            continue
                        if len(entries) >= MAX_ARCHIVE_FILES:
                            entries.append({"name": m.name, "skipped": "archive file count limit"})
                            break
                        if m.size > MAX_ARCHIVE_FILE_BYTES:
                            entries.append({"name": m.name, "skipped": "file too large"})
                            continue
                        total += m.size
                        if total > MAX_ARCHIVE_TOTAL_BYTES:
                            entries.append({"name": m.name, "skipped": "archive size limit"})
                            break
                        f = t.extractfile(m)
                        if not f:
                            continue
                        data = f.read(MAX_ARCHIVE_FILE_BYTES + 1)
                        if len(data) > MAX_ARCHIVE_FILE_BYTES:
                            entries.append({"name": m.name, "skipped": "file too large"})
                            continue
                        entries.append({"name": m.name, "size": len(data), "data": data})

        lines = [f"Archive: {p.name}", "Contents:"]
        for e in entries:
            if 'skipped' in e:
                lines.append(f"- {e['name']} (skipped: {e['skipped']})")
            else:
                lines.append(f"- {e['name']} ({e['size']} bytes)")
        extracted = [e for e in entries if 'data' in e]
        return ParseResult(blocks=[ParseBlock(text="\n".join(lines), section_header=f"Archive: {p.name}", metadata={"archive_entries": [ {k:v for k,v in e.items() if k!='data'} for e in entries]})], metadata={"extracted_files": extracted})

    def _parse_7z(self, p: Path) -> ParseResult:
        try:
            import py7zr  # type: ignore
        except Exception as e:
            return ParseResult(blocks=[ParseBlock(text=f"7z archive detected: {p.name}. Install py7zr for extraction.")], warning=f"7z parsing unavailable for {p.name}: {e}")
        entries = []
        total = 0
        with py7zr.SevenZipFile(p, mode='r') as z:
            infos = z.list()
            names = []
            for info in infos[:MAX_ARCHIVE_FILES]:
                if getattr(info, 'is_directory', False):
                    continue
                size = getattr(info, 'uncompressed', 0) or 0
                if size > MAX_ARCHIVE_FILE_BYTES:
                    entries.append({"name": info.filename, "skipped": "file too large"})
                    continue
                total += size
                if total > MAX_ARCHIVE_TOTAL_BYTES:
                    entries.append({"name": info.filename, "skipped": "archive size limit"})
                    break
                names.append(info.filename)
            if names:
                read = z.read(names)
                for name, bio in read.items():
                    data = bio.read()
                    entries.append({"name": name, "size": len(data), "data": data})
        lines = [f"Archive: {p.name}", "Contents:"]
        for e in entries:
            if 'skipped' in e:
                lines.append(f"- {e['name']} (skipped: {e['skipped']})")
            else:
                lines.append(f"- {e['name']} ({e['size']} bytes)")
        extracted = [e for e in entries if 'data' in e]
        return ParseResult(blocks=[ParseBlock(text="\n".join(lines), section_header=f"Archive: {p.name}")], metadata={"extracted_files": extracted})
