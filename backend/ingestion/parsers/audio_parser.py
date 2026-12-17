from __future__ import annotations

from pathlib import Path

from .base import BaseParser, ParseBlock, ParseResult


class AudioParser(BaseParser):
    extensions = (".mp3", ".wav", ".m4a", ".mp4")

    def parse(self, path: str, *, virtual_path: str | None = None) -> ParseResult:
        p = Path(path)
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception:
            return ParseResult(
                blocks=[ParseBlock(text=f"Audio file queued for transcription when faster-whisper is installed: {p.name}", section_header="Audio Transcript")],
                warning=f"Audio transcription unavailable for {p.name} (faster-whisper not installed)."
            )
        try:
            model = WhisperModel("base", device="cpu", compute_type="int8")
            segments, _info = model.transcribe(str(p))
            blocks = []
            for seg in segments:
                start = int(seg.start)
                end = int(seg.end)
                txt = (seg.text or "").strip()
                if txt:
                    blocks.append(ParseBlock(text=f"[{start}s-{end}s] {txt}", section_header=f"Transcript: {p.name}", page_number=0))
            if not blocks:
                blocks = [ParseBlock(text=f"No speech detected in {p.name}", section_header=f"Transcript: {p.name}")]
            return ParseResult(blocks=blocks)
        except Exception as e:
            return ParseResult(blocks=[ParseBlock(text=f"Audio transcription failed for {p.name}: {e}")], warning=f"Audio transcription failed for {p.name}: {e}")
