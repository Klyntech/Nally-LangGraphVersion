"""Afrobeats-first music engine for Nally.

Not generic loops: pattern knowledge is grounded in Lagos / Accra production
practice (syncopated kick, clave rim, interlocking perc, log-drum bass) and
artist-shaped *profiles* (tempo, density, bass role) — never copies of songs.
"""

from agent.music.engine import generate_beat, list_styles

__all__ = ["generate_beat", "list_styles"]
