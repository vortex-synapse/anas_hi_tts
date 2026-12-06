"""Long-form Hindi/Hinglish text chunker and 50ms crossfade audio stitcher."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TextChunk:
    """A bounded sentence/clause chunk with paragraph-boundary metadata."""

    text: str
    is_paragraph_end: bool = False


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।\.!\?])\s+")


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    if len(sentence) <= max_chars:
        return [sentence]

    # Try splitting on commas/semicolons first.
    clauses = re.split(r"(?<=[,;:])\s+", sentence)
    chunks: list[str] = []
    current = ""
    for clause in clauses:
        if not clause:
            continue
        candidate = f"{current} {clause}".strip() if current else clause
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
                current = ""
            if len(clause) <= max_chars:
                current = clause
            else:
                # Word-level wrap fallback.
                words = clause.split()
                buf = ""
                for w in words:
                    cand_w = f"{buf} {w}".strip() if buf else w
                    if len(cand_w) <= max_chars:
                        buf = cand_w
                    else:
                        if buf:
                            chunks.append(buf)
                        buf = w[:max_chars] if len(w) > max_chars else w
                if buf:
                    current = buf
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, max_chars: int = 220) -> list[TextChunk]:
    """Split normalized Hindi/Hinglish text into <= max_chars sentence/paragraph chunks."""
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+|\r?\n", text.strip()) if p.strip()]
    all_chunks: list[TextChunk] = []

    for p_idx, para in enumerate(paragraphs):
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        units: list[str] = []
        for sent in sentences:
            units.extend(_split_long_sentence(sent, max_chars=max_chars))

        # Pack consecutive short sentences together up to max_chars within a paragraph.
        packed: list[str] = []
        buf = ""
        for unit in units:
            cand = f"{buf} {unit}".strip() if buf else unit
            if len(cand) <= max_chars:
                buf = cand
            else:
                if buf:
                    packed.append(buf)
                buf = unit
        if buf:
            packed.append(buf)

        for u_idx, chunk_str in enumerate(packed):
            is_last_in_para = u_idx == len(packed) - 1
            is_last_overall = p_idx == len(paragraphs) - 1
            all_chunks.append(
                TextChunk(
                    text=chunk_str,
                    is_paragraph_end=is_last_in_para and not is_last_overall,
                )
            )

    return all_chunks


def stitch_audio(
    chunks_audio: list[np.ndarray],
    is_paragraph_end: list[bool] | None = None,
    sample_rate: int = 24_000,
    crossfade_ms: float = 50.0,
    paragraph_pause_ms: float = 350.0,
) -> np.ndarray:
    """Stitch synthesized audio chunks with 50ms crossfade and configurable paragraph pause."""
    if not chunks_audio:
        return np.zeros(0, dtype=np.float32)

    cleaned = [np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks_audio if len(c) > 0]
    if not cleaned:
        return np.zeros(0, dtype=np.float32)
    if len(cleaned) == 1:
        return np.clip(cleaned[0], -1.0, 1.0).astype(np.float32)

    flags = is_paragraph_end if is_paragraph_end is not None else [False] * len(cleaned)
    cf_samples = max(0, int(round(sample_rate * crossfade_ms / 1000.0)))
    pause_samples = max(0, int(round(sample_rate * paragraph_pause_ms / 1000.0)))

    output = cleaned[0].copy()
    for i in range(1, len(cleaned)):
        nxt = cleaned[i]
        if flags[i - 1] and pause_samples > 0:
            pause = np.zeros(pause_samples, dtype=np.float32)
            output = np.concatenate([output, pause, nxt])
            continue

        fade_len = min(cf_samples, len(output) // 2, len(nxt) // 2)
        if fade_len > 1:
            t = np.linspace(0.0, np.pi / 2.0, fade_len, dtype=np.float32)
            fade_out = np.cos(t)
            fade_in = np.sin(t)
            overlap = output[-fade_len:] * fade_out + nxt[:fade_len] * fade_in
            output = np.concatenate([output[:-fade_len], overlap, nxt[fade_len:]])
        else:
            output = np.concatenate([output, nxt])

    return np.clip(output, -1.0, 1.0).astype(np.float32)
