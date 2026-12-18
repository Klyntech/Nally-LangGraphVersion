"""16-step Afrobeats pattern grids + artist-shaped variants.

Steps are sixteenth notes in one bar. Velocities 1-127.
"""

from __future__ import annotations

from agent.music.knowledge import (
    CHH,
    CLAP,
    CONGA_H,
    CONGA_L,
    COWBELL,
    KICK,
    OHH,
    RIM,
    SHAKER,
    STYLES,
    TOM,
)

# Each pattern: list of (note, step, velocity) for ONE bar. Repeated for N bars
# with light humanisation applied in the engine.

def _hits(note: int, steps: list[int], vel: int = 100) -> list[tuple[int, int, int]]:
    return [(note, s, vel) for s in steps]


def pattern_for(style: str) -> list[tuple[int, int, int]]:
    style = (style or "lagos_bounce").lower().strip()
    if style not in STYLES:
        # fuzzy
        for k in STYLES:
            if style in k or k in style:
                style = k
                break
        else:
            style = "lagos_bounce"

    if style == "burna_density":
        return (
            _hits(KICK, [0, 6, 8, 14], 110)
            + _hits(CLAP, [4, 12], 100)
            + _hits(RIM, [0, 6, 10, 12], 85)
            + _hits(SHAKER, list(range(16)), 55)
            + _hits(CHH, [2, 4, 6, 8, 10, 12, 14], 70)
            + _hits(CONGA_L, [3, 7, 11], 80)
            + _hits(CONGA_H, [5, 9, 13, 15], 75)
            + _hits(COWBELL, [7, 15], 60)
        )
    if style == "rema_bright":
        return (
            _hits(KICK, [0, 6, 10], 115)
            + _hits(CLAP, [4, 12], 105)
            + _hits(RIM, [2, 8, 14], 70)
            + [(SHAKER, s, 50 + (15 if s % 2 == 0 else 0)) for s in range(16)]
            + _hits(CHH, list(range(0, 16, 2)), 65)
            + _hits(OHH, [7, 15], 55)
            + _hits(CONGA_H, [5, 11], 70)
        )
    if style == "buju_smooth":
        return (
            _hits(KICK, [0, 7, 10], 95)
            + _hits(CLAP, [4, 12], 88)
            + _hits(RIM, [6, 14], 55)
            + [(SHAKER, s, 40 + (10 if s % 2 else 0)) for s in range(16)]
            + _hits(CHH, [2, 6, 10, 14], 50)
            + _hits(CONGA_L, [3, 11], 60)
        )
    if style == "amapiano_log":
        # drums only; log melody is separate pitched track
        return (
            _hits(KICK, [0, 4, 8, 12], 100)  # steadier
            + _hits(CLAP, [4, 12], 95)
            + [(SHAKER, s, 48 + (12 if s % 2 == 0 else 0)) for s in range(16)]
            + _hits(OHH, [2, 6, 10, 14], 45)
            + _hits(CHH, list(range(16)), 35)
            + _hits(COWBELL, [6, 14], 50)
        )
    # lagos_bounce default — 3-3-2 family kick + clave rim
    return (
        _hits(KICK, [0, 6, 8, 14], 112)
        + _hits(CLAP, [4, 12], 100)
        + _hits(RIM, [0, 6, 12, 4, 8], 78)  # 3-2-ish spread across accents
        + [(SHAKER, s, 52 + (14 if s % 2 == 0 else 0)) for s in range(16)]
        + _hits(CHH, [2, 4, 6, 8, 10, 12, 14], 62)
        + _hits(CONGA_L, [3, 7, 11], 72)
        + _hits(CONGA_H, [5, 9, 13], 68)
        + _hits(TOM, [15], 60)
    )


def log_melody(style: str, key_root_midi: int = 41) -> list[tuple[int, int, int]]:
    """Pitched log-drum style hits (channel melodic). root ~ F2=41."""
    r = key_root_midi
    if style == "amapiano_log":
        # two-bar idea flattened to one bar call; engine repeats
        return [
            (r, 0, 110),
            (r, 3, 95),
            (r + 7, 7, 100),  # fifth
            (r, 10, 90),
            (r + 3, 13, 95),  # minor third
        ]
    if style in ("burna_density", "lagos_bounce"):
        return [
            (r, 0, 100),
            (r, 6, 85),
            (r + 5, 10, 90),
            (r, 14, 80),
        ]
    if style == "rema_bright":
        return [(r, 0, 105), (r + 7, 8, 90), (r, 12, 85)]
    return [(r, 0, 90), (r, 8, 75)]
