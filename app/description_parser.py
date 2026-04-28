"""
Description parser for radiology study descriptions.

Pure functions that extract structured signals from free-text study
descriptions:

- modality (CT, MRI, XR, US, etc.)
- body regions (brain, chest, abdomen, etc.)
- laterality (left, right, bilateral, none)

All classification knowledge is supplied by the caller as plain config dicts;
the parser holds no constants of its own.
"""

from __future__ import annotations


def normalize(desc: str) -> str:
    """Uppercase, strip, collapse whitespace, pad with spaces.

    Padding is what lets keywords use leading/trailing spaces as cheap word
    boundaries (for example, ``" PET "`` to avoid matching ``PETROUS``).
    """
    cleaned = " ".join(desc.upper().split())
    return f" {cleaned} "


def extract_modality(desc: str, modality_rules: list[dict]) -> str:
    """Extract imaging modality from a study description.

    Rules are evaluated in order; the first match wins. Place specific
    patterns ahead of generic ones in config to avoid collisions.
    """
    normalized = normalize(desc)
    for rule in modality_rules:
        for pattern in rule["patterns"]:
            if pattern.upper() in normalized:
                return rule["modality"]
    return "UNKNOWN"


def extract_body_regions(desc: str, region_config: dict[str, dict]) -> set[str]:
    """Extract every matching body region from a study description.

    Each region defines a list of keywords and an optional list of
    ``exclude_patterns``. The semantics are: ``exclude_patterns`` are masked
    out of the normalized description before keyword matching, so a phrase
    like ``HEAD AND NECK`` can suppress an ambiguous ``HEAD`` keyword
    without poisoning an unambiguous ``BRAIN`` keyword in the same string.
    """
    normalized = normalize(desc)
    regions: set[str] = set()
    for region_name, region_def in region_config.items():
        excludes = [e.upper() for e in region_def.get("exclude_patterns", [])]
        haystack = normalized
        for excl in excludes:
            if excl in haystack:
                haystack = haystack.replace(excl, " ")
        for keyword in region_def["keywords"]:
            if keyword.upper() in haystack:
                regions.add(region_name)
                break
    return regions


def extract_laterality(desc: str, laterality_patterns: dict[str, list[str]]) -> str:
    """Return one of ``left``, ``right``, ``bilateral``, or ``none``.

    Bilateral is detected first because phrases like ``BILAT`` would
    otherwise be split into a left+right conflict and re-coalesced; checking
    explicitly is cheaper and clearer.
    """
    normalized = normalize(desc)

    if any(p.upper() in normalized for p in laterality_patterns.get("bilateral", [])):
        return "bilateral"

    has_right = any(
        p.upper() in normalized for p in laterality_patterns.get("right", [])
    )
    has_left = any(
        p.upper() in normalized for p in laterality_patterns.get("left", [])
    )

    if has_right and has_left:
        return "bilateral"
    if has_right:
        return "right"
    if has_left:
        return "left"
    return "none"
