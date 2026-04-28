"""
Rule engine for classifying whether a prior study is relevant to the current
study.

The engine is config-driven: every keyword, adjacency, and threshold lives in
``config/rules.yaml`` and is passed in at construction time. The class itself
holds no global state.

Pipeline:
  1. Exact normalized description match -> relevant.
  2. Modality compatibility check -> not relevant if incompatible.
  3. Whole-body / bone-scan special cases -> relevant when partner region is
     in the configured set.
  4. Body-region overlap (direct, adjacent, or modality-gated conditional
     adjacency) -> not relevant if no overlap.
  5. Laterality conflict on shared/adjacent unilateral regions -> not
     relevant on conflict.
  6. Score is direct_overlap_score for direct overlaps and adjacent_score for
     adjacency-only matches; threshold then converts to bool.

Note on study_date: we deliberately do not consume the date in inference.
Time-gap was evaluated as a tiebreaker via grouped CV and shown to be neutral
or slightly harmful when given enough weight to flip predictions, so it was
excluded. The field is still part of the API contract and is parsed by
Pydantic.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.description_parser import (
    extract_body_regions,
    extract_laterality,
    extract_modality,
    normalize,
)


class RuleEngine:
    """Config-driven relevance classifier."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self._thresholds = config["thresholds"]
        self._modality_rules = config["modality_rules"]
        self._modality_compat = config["modality_compatibility"]
        self._body_regions = config["body_regions"]
        self._unilateral_regions = set(config["unilateral_regions"])
        self._wholebody_regions = set(config["wholebody_relevant_regions"])
        self._bone_scan_regions = set(config["bone_scan_relevant_regions"])
        self._laterality_patterns = config["laterality_patterns"]

        self._adjacent_set: set[frozenset[str]] = {
            frozenset(pair) for pair in config["adjacent_regions"]
        }

        self._conditional_adjacent: list[tuple[frozenset[str], set[str]]] = [
            (frozenset(entry["pair"]), set(entry["require_modalities"]))
            for entry in config.get("conditional_adjacent_regions", [])
        ]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(self, current_desc: str, prior_desc: str) -> bool:
        """Return True if the prior study is predicted to be relevant."""
        return self.score(current_desc, prior_desc) >= self._thresholds["relevant"]

    def score(self, current_desc: str, prior_desc: str) -> float:
        """Return a relevance score in [0.0, 1.0].

        The scorer is effectively binary in practice — it returns 0.0,
        ``adjacent_score``, ``direct_overlap_score``, or 1.0. The float
        signature is kept so the threshold can be tuned in config without a
        code change if a more graded scorer is ever introduced.
        """
        curr_norm = normalize(current_desc)
        prior_norm = normalize(prior_desc)
        if curr_norm == prior_norm:
            return 1.0

        curr_mod = extract_modality(current_desc, self._modality_rules)
        prior_mod = extract_modality(prior_desc, self._modality_rules)

        if not self._modalities_compatible(curr_mod, prior_mod):
            return 0.0

        curr_regions = extract_body_regions(current_desc, self._body_regions)
        prior_regions = extract_body_regions(prior_desc, self._body_regions)

        # Whole-body and bone-scan special cases: a single side carrying the
        # marker region is relevant to any partner in the configured set.
        if self._matches_special(curr_regions, prior_regions, "wholebody",
                                 self._wholebody_regions):
            return self._thresholds["direct_overlap_score"]
        if self._matches_special(curr_regions, prior_regions, "bone_scan",
                                 self._bone_scan_regions):
            return self._thresholds["direct_overlap_score"]

        # If either side has no detected region we bail to "not relevant".
        # The dataset is 76% not-relevant, so this default is conservative
        # and avoids manufacturing false positives from unparseable text.
        if not curr_regions or not prior_regions:
            return 0.0

        direct_overlap = curr_regions & prior_regions
        adjacency_pairs = self._matching_adjacent_pairs(curr_regions, prior_regions)
        conditional_pairs = self._matching_conditional_pairs(
            curr_regions, prior_regions, curr_mod, prior_mod
        )

        if not direct_overlap and not adjacency_pairs and not conditional_pairs:
            return 0.0

        if self._laterality_blocks(
            current_desc, prior_desc,
            direct_overlap | adjacency_pairs | conditional_pairs,
        ):
            return 0.0

        if direct_overlap:
            return self._thresholds["direct_overlap_score"]
        return self._thresholds["adjacent_score"]

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _modalities_compatible(self, mod_a: str, mod_b: str) -> bool:
        # UNKNOWN is treated as a wildcard: we don't have enough information
        # to reject the pair on modality grounds alone.
        if mod_a == "UNKNOWN" or mod_b == "UNKNOWN":
            return True
        return mod_b in self._modality_compat.get(mod_a, [])

    def _matches_special(
        self,
        regions_a: set[str],
        regions_b: set[str],
        marker: str,
        partners: set[str],
    ) -> bool:
        """A sided check: the marker region on one side and a partner region
        on the other side qualifies as relevant.
        """
        if marker in regions_a and (regions_b & partners):
            return True
        if marker in regions_b and (regions_a & partners):
            return True
        return False

    def _matching_adjacent_pairs(
        self, regions_a: set[str], regions_b: set[str]
    ) -> set[str]:
        result: set[str] = set()
        for ra in regions_a:
            for rb in regions_b:
                if frozenset({ra, rb}) in self._adjacent_set:
                    result.add(ra)
                    result.add(rb)
        return result

    def _matching_conditional_pairs(
        self,
        regions_a: set[str],
        regions_b: set[str],
        mod_a: str,
        mod_b: str,
    ) -> set[str]:
        result: set[str] = set()
        for pair, required_mods in self._conditional_adjacent:
            if mod_a not in required_mods or mod_b not in required_mods:
                continue
            for ra in regions_a:
                for rb in regions_b:
                    if frozenset({ra, rb}) == pair:
                        result.add(ra)
                        result.add(rb)
        return result

    def _laterality_blocks(
        self,
        current_desc: str,
        prior_desc: str,
        relevant_regions: set[str],
    ) -> bool:
        """Return True if the pair should be rejected due to a laterality
        conflict on a shared or adjacent unilateral region.
        """
        if not (relevant_regions & self._unilateral_regions):
            return False
        curr_lat = extract_laterality(current_desc, self._laterality_patterns)
        prior_lat = extract_laterality(prior_desc, self._laterality_patterns)
        # An unspecified or bilateral side is never a conflict.
        if curr_lat in ("none", "bilateral") or prior_lat in ("none", "bilateral"):
            return False
        return curr_lat != prior_lat


# ----------------------------------------------------------------------
# Bounded LRU cache wrapper
# ----------------------------------------------------------------------


def create_cached_predictor(
    engine: RuleEngine, maxsize: int = 10_000
) -> "CachedPredictor":
    """Create a bounded-cache wrapper around the rule engine."""
    return CachedPredictor(engine, maxsize)


class CachedPredictor:
    """LRU-bounded cache wrapper for the rule engine.

    The cache key is the (normalized current desc, normalized prior desc)
    tuple — dates are intentionally excluded from the key because they are
    not consumed in inference and would otherwise inflate cache entries with
    duplicates of identical predictions.
    """

    def __init__(self, engine: RuleEngine, maxsize: int = 10_000):
        self._engine = engine

        @lru_cache(maxsize=maxsize)
        def _cached_predict(current_norm: str, prior_norm: str) -> bool:
            return engine.predict(current_norm, prior_norm)

        self._cached_predict = _cached_predict

    def predict(self, current_desc: str, prior_desc: str) -> bool:
        """Predict with caching. Identical normalized descriptions reuse the
        cached result regardless of original whitespace or casing.
        """
        return self._cached_predict(normalize(current_desc), normalize(prior_desc))

    @property
    def cache_stats(self) -> dict:
        info = self._cached_predict.cache_info()
        return {
            "hits": info.hits,
            "misses": info.misses,
            "maxsize": info.maxsize,
            "currsize": info.currsize,
        }

    def clear_cache(self) -> None:
        self._cached_predict.cache_clear()
