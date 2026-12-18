"""Compose Afrobeats beat → MIDI + WAV/MP3 in workspace."""

from __future__ import annotations

import json
import random
from pathlib import Path

from mido import Message, MetaMessage, MidiFile, MidiTrack, bpm2tempo

from agent.music.knowledge import STYLES
from agent.music.patterns import log_melody, pattern_for
from agent.music.synth import render_events, wav_to_mp3, write_wav
from agent.workspace import get_workspace, safe_path


def list_styles() -> str:
    lines = ["Afrobeats styles available:"]
    for k, v in STYLES.items():
        lines.append(
            f"- {k}: {v['label']} | default {v['bpm_default']} BPM | {v['description']}"
        )
    return "\n".join(lines)


def generate_beat(
    *,
    style: str = "lagos_bounce",
    bpm: int | None = None,
    bars: int = 8,
    name: str = "beat",
    seed: int | None = None,
    render_audio: bool = True,
) -> dict:
    style = (style or "lagos_bounce").lower().strip()
    if style not in STYLES:
        for k in STYLES:
            if style in k or k in style:
                style = k
                break
        else:
            style = "lagos_bounce"
    meta = STYLES[style]
    lo, hi = meta["bpm_range"]
    bpm = int(bpm or meta["bpm_default"])
    bpm = max(lo - 5, min(hi + 5, bpm))
    bars = max(2, min(32, int(bars or meta["bars_default"])))
    rng = random.Random(seed if seed is not None else hash((style, bpm, bars, name)) & 0xFFFFFFFF)

    bar_pattern = pattern_for(style)
    log_pat = log_melody(style)

    # MIDI
    mid = MidiFile(ticks_per_beat=480)
    drums = MidiTrack()
    bass = MidiTrack()
    mid.tracks.append(drums)
    mid.tracks.append(bass)
    tempo = bpm2tempo(bpm)
    drums.append(MetaMessage("set_tempo", tempo=tempo, time=0))
    drums.append(MetaMessage("track_name", name="drums", time=0))
    bass.append(MetaMessage("track_name", name="log_bass", time=0))
    bass.append(Message("program_change", program=38, time=0))  # synth bass

    tp16 = 480 // 4  # ticks per 16th

    # Build absolute tick events then convert to delta
    drum_events: list[tuple[int, int, int]] = []  # tick, note, vel
    bass_events: list[tuple[int, int, int]] = []
    audio_events: list[tuple[float, int, int]] = []

    for bar in range(bars):
        base = bar * 16
        for note, step, vel in bar_pattern:
            # humanise velocity ±8
            v = max(1, min(127, vel + rng.randint(-8, 8)))
            tick = (base + step) * tp16
            drum_events.append((tick, note, v))
            t_sec = (base + step) * (60.0 / bpm / 4.0)
            # tiny swing on off 16ths
            if step % 2 == 1:
                t_sec += (60.0 / bpm / 4.0) * 0.04
            audio_events.append((t_sec, note, v))
        for note, step, vel in log_pat:
            v = max(1, min(127, vel + rng.randint(-5, 5)))
            tick = (base + step) * tp16
            bass_events.append((tick, note, v))
            t_sec = (base + step) * (60.0 / bpm / 4.0)
            audio_events.append((t_sec, note, v))

    def _write_track(track, events, channel=0):
        # Expand to on/off absolute ticks, then sort and emit non-negative deltas.
        abs_msgs: list[tuple[int, Message]] = []
        dur = max(1, tp16 // 2)
        for tick, note, vel in events:
            abs_msgs.append((tick, Message("note_on", note=note, velocity=vel, time=0, channel=channel)))
            abs_msgs.append((tick + dur, Message("note_off", note=note, velocity=0, time=0, channel=channel)))
        abs_msgs.sort(key=lambda x: x[0])
        last = 0
        for tick, msg in abs_msgs:
            msg.time = max(0, tick - last)
            track.append(msg)
            last = tick

    _write_track(drums, drum_events, channel=9)  # GM drums
    _write_track(bass, bass_events, channel=0)

    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:40] or "beat"
    rel_dir = f"music/{safe_name}"
    out_dir = safe_path(rel_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    midi_rel = f"{rel_dir}/{safe_name}.mid"
    mid.save(str(safe_path(midi_rel)))

    duration_s = bars * 4 * (60.0 / bpm)
    meta_path = out_dir / "project.json"
    project = {
        "name": safe_name,
        "style": style,
        "style_label": meta["label"],
        "bpm": bpm,
        "bars": bars,
        "duration_s": round(duration_s, 2),
        "description": meta["description"],
        "refs": meta.get("refs", []),
        "files": {"midi": midi_rel},
    }

    wav_rel = mp3_rel = None
    if render_audio:
        samples = render_events(audio_events, duration_s)
        wav_rel = f"{rel_dir}/{safe_name}.wav"
        mp3_rel = f"{rel_dir}/{safe_name}.mp3"
        write_wav(safe_path(wav_rel), samples)
        if wav_to_mp3(safe_path(wav_rel), safe_path(mp3_rel)):
            project["files"]["mp3"] = mp3_rel
            project["files"]["wav"] = wav_rel
        else:
            project["files"]["wav"] = wav_rel
            project["audio_note"] = "mp3 encode failed; wav available"

    meta_path.write_text(json.dumps(project, indent=2), encoding="utf-8")
    project["files"]["project"] = f"{rel_dir}/project.json"
    return project
