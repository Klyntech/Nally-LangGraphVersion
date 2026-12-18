"""music tool — Afrobeats-first beat production for Nally."""

from __future__ import annotations

from typing import Literal, Optional

from langchain_core.tools import tool

from agent.music.engine import generate_beat, list_styles


@tool
def music(
    action: Literal["beat", "styles", "list_styles"] = "beat",
    style: str = "lagos_bounce",
    bpm: int = 0,
    bars: int = 8,
    name: str = "afro_beat",
    seed: int = 0,
    render_audio: bool = True,
) -> str:
    """
    Produce Afrobeats-oriented beats (not generic EDM).

    Use for drum/perc beds shaped by Lagos Afrobeats practice: syncopated
    kick, clave rim, interlocking shaker/conga, optional log-drum bass.
    Styles map to production tendencies (lagos_bounce, burna_density,
    rema_bright, buju_smooth, amapiano_log) — they are NOT copies of songs.

    Actions:
    - styles / list_styles: show available style ids and descriptions
    - beat: generate MIDI + WAV/MP3 into workspace/music/<name>/

    Args:
        action: styles | beat
        style: one of lagos_bounce, burna_density, rema_bright, buju_smooth, amapiano_log
        bpm: tempo (0 = style default)
        bars: length in bars (2-32)
        name: folder/file name under workspace/music/
        seed: optional RNG seed (0 = derived)
        render_audio: also write wav/mp3 preview
    """
    if action in ("styles", "list_styles"):
        return list_styles()
    try:
        project = generate_beat(
            style=style,
            bpm=bpm or None,
            bars=bars,
            name=name,
            seed=seed or None,
            render_audio=render_audio,
        )
    except Exception as e:
        return f"music error: {type(e).__name__}: {e}"
    files = project.get("files") or {}
    lines = [
        f"Generated {project.get('style_label')} @ {project.get('bpm')} BPM, "
        f"{project.get('bars')} bars (~{project.get('duration_s')}s).",
        f"Style id: {project.get('style')}",
        f"Description: {project.get('description')}",
        "Files:",
    ]
    for k, v in files.items():
        lines.append(f"  - {k}: {v}")
    return "\n".join(lines)
