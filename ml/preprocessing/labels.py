"""Raw-label normalisation and mapping to LensNet model classes.

Encoding finding (verified at byte level): the three Web Attack labels in
``Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`` contain the bytes
``EF BF BD`` (U+FFFD, the Unicode *replacement character*) between
"Web Attack" and the attack name. The original character (most likely an en
dash) was already lost when the published CSV was created, so it cannot be
recovered by decoding differently. We therefore normalise any dash-like or
replacement character to a plain ASCII hyphen.
"""

from __future__ import annotations

import re

from ml.config import RAW_TO_CLASS

# Replacement char, en dash, em dash, minus sign, non-breaking hyphen, etc.
_DASH_LIKE = re.compile(r"[�‐‑‒–—―−]")


class UnknownLabelError(ValueError):
    """Raised when a label is not part of the approved label strategy."""


def normalize_raw_label(label: str) -> str:
    """Return a canonical form of a raw CICIDS2017 label.

    - strips surrounding whitespace
    - replaces dash-like / replacement characters with ``-``
    - collapses runs of whitespace
    - spaces a hyphen consistently in "Web Attack - X"

    >>> normalize_raw_label("Web Attack � Sql Injection")
    'Web Attack - Sql Injection'
    """
    if label is None:
        raise UnknownLabelError("Label is missing")
    text = _DASH_LIKE.sub("-", str(label))
    text = " ".join(text.split())
    text = re.sub(r"^Web Attack\s*-\s*", "Web Attack - ", text)
    if not text:
        raise UnknownLabelError("Label is empty")
    return text


def map_to_class(normalized_label: str) -> str | None:
    """Map a *normalised* raw label to its model class.

    Returns ``None`` for known labels that are excluded from the model
    (Infiltration, Heartbleed). Raises ``UnknownLabelError`` for anything not
    in the approved mapping so new labels can never slip in unnoticed.
    """
    try:
        return RAW_TO_CLASS[normalized_label]
    except KeyError:
        raise UnknownLabelError(
            f"Label {normalized_label!r} is not in the approved label mapping"
        ) from None
