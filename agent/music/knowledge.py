"""Hard analysis notes for Afrobeats production (Nally music domain).

Sources synthesised from production practice (Lagos street-pop / Afrobeats):
- Tempo cluster ~95–115 BPM (median ~110 across catalogs)
- Kick often 3-3-2 / tresillo-adjacent, NOT four-on-the-floor
- Clap/rim on backbeat with clave-style offsets (3-2 / 2-3 feel)
- 16th shaker holds the grid while kick tumbles
- Perc (conga/bongo/shekere/wood) answers in the gaps
- Log drum (amapiano inheritance): pitched, percussive bass melody

Artist *profiles* capture production tendencies for style selection.
They are not voice models and do not reproduce copyrighted recordings.
"""

from __future__ import annotations

# 16-step grid indices are 0..15 within a bar (sixteenth notes).

STYLES: dict[str, dict] = {
    "lagos_bounce": {
        "label": "Lagos bounce (classic Afrobeats)",
        "bpm_default": 108,
        "bpm_range": (100, 112),
        "bars_default": 8,
        "description": (
            "Syncopated kick (3-3-2 family), clap on 2 and 4, "
            "clave-leaning rim, continuous shaker, answering congas."
        ),
        "refs": ["Wizkid-era Lagos feel", "party Afropop bed"],
    },
    "burna_density": {
        "label": "Dense Afro-fusion bed",
        "bpm_default": 104,
        "bpm_range": (98, 108),
        "bars_default": 8,
        "description": (
            "Slightly slower, thicker perc stack, warmer pocket, "
            "rim more present, room for melodic top-lines."
        ),
        "refs": ["Burna Boy fusion density (production tendency)"],
    },
    "rema_bright": {
        "label": "Bright young bounce",
        "bpm_default": 110,
        "bpm_range": (105, 114),
        "bars_default": 8,
        "description": (
            "Tighter kick, brighter shaker emphasis, sparser low end gaps "
            "for a punchy modern vocal bed."
        ),
        "refs": ["Rema-era bright bounce (production tendency)"],
    },
    "buju_smooth": {
        "label": "Smooth Afro-R&B pocket",
        "bpm_default": 100,
        "bpm_range": (94, 104),
        "bars_default": 8,
        "description": (
            "Softer kick velocities, airy hats, less aggressive rim, "
            "more space for melodic / R&B-leaning tops."
        ),
        "refs": ["BNXN / Buju smooth pocket (production tendency)"],
    },
    "amapiano_log": {
        "label": "Amapiano-leaning log groove",
        "bpm_default": 112,
        "bpm_range": (108, 118),
        "bars_default": 8,
        "description": (
            "Steady or broken kick, relentless shaker, pitched log-drum "
            "bassline speaking in the gaps (amapiano inheritance)."
        ),
        "refs": ["Amapiano log-drum role in modern Afrobeats"],
    },
}

# GM drum map notes we use
KICK = 36
CLAP = 39
RIM = 37
CHH = 42
OHH = 46
CONGA_H = 62
CONGA_L = 64
SHAKER = 70  # maracas
COWBELL = 56
TOM = 45
