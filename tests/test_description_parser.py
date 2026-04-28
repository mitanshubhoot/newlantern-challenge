"""Tests for modality extraction, region extraction edge cases, and the
cross-modal compatibility matrix."""

import pytest

from app.description_parser import (
    extract_body_regions,
    extract_laterality,
    extract_modality,
    normalize,
)


class TestNormalize:
    def test_pads_with_spaces(self):
        assert normalize("CT CHEST") == " CT CHEST "

    def test_collapses_internal_whitespace(self):
        assert normalize("CT   CHEST   WO") == " CT CHEST WO "

    def test_uppercases(self):
        assert normalize("ct chest") == " CT CHEST "

    def test_idempotent(self):
        once = normalize("CT  Chest")
        twice = normalize(once)
        assert once == twice


class TestModalityExtraction:
    def test_ct(self, config):
        assert extract_modality("CT CHEST WITH CNTRST", config["modality_rules"]) == "CT"

    def test_ct_angio(self, config):
        assert extract_modality("CT angio carotid", config["modality_rules"]) == "CT"

    def test_mri(self, config):
        assert extract_modality("MRI BRAIN WITHOUT CONTRAST", config["modality_rules"]) == "MRI"

    def test_xr(self, config):
        assert extract_modality("XR Chest 1V Frontal Only", config["modality_rules"]) == "XR"

    def test_xr_views(self, config):
        assert extract_modality("CHEST 2 VIEW FRONTAL & LATRL", config["modality_rules"]) == "XR"

    def test_us(self, config):
        assert extract_modality("US ABDOMINAL", config["modality_rules"]) == "US"

    def test_us_ultrasound(self, config):
        assert extract_modality("ULTRASOUND BILAT SCREEN COMP", config["modality_rules"]) == "US"

    def test_mammo(self, config):
        assert extract_modality("MAMMOGRAPHY SCREENING BILATERAL", config["modality_rules"]) == "MAMMO"

    def test_mammo_mam(self, config):
        assert extract_modality("MAM screen BI with tomo", config["modality_rules"]) == "MAMMO"

    def test_dxa(self, config):
        assert extract_modality("DXA (Hip/Spine Only)", config["modality_rules"]) == "DXA"

    def test_bone_density(self, config):
        assert extract_modality("BONE DENSITY (HIP/SPINE)", config["modality_rules"]) == "DXA"

    def test_nm(self, config):
        assert extract_modality("NM myo perf SPECT rest & str", config["modality_rules"]) == "NM"

    def test_pet(self, config):
        assert extract_modality("PET/CT skull to thigh sbq/F18", config["modality_rules"]) == "PET"

    def test_petct_with_slash_variant(self, config):
        assert extract_modality("PET-CT skull base to mid thigh", config["modality_rules"]) == "PET"

    def test_echo(self, config):
        assert extract_modality("ECHO 2D Mmode transthorac TTE", config["modality_rules"]) == "ECHO"

    def test_echo_transesophageal(self, config):
        assert extract_modality("ECHO Transesophageal", config["modality_rules"]) == "ECHO"

    def test_eeg(self, config):
        assert extract_modality("NE EEG Request", config["modality_rules"]) == "EEG"

    def test_unknown(self, config):
        assert extract_modality("Chest", config["modality_rules"]) == "UNKNOWN"

    def test_carotid_us(self, config):
        assert extract_modality("CAROTID ULTRASOUND", config["modality_rules"]) == "US"

    def test_pet_takes_precedence_over_ct(self, config):
        # Pet/CT must resolve to PET, not CT — verifies rule ordering.
        assert extract_modality("PET/CT BODY", config["modality_rules"]) == "PET"


class TestModalityCompatibility:
    def test_ct_ct_compatible(self, engine):
        assert engine.predict("CT CHEST WITH CNTRST", "CT CHEST WITHOUT CNTRST") is True

    def test_ct_mri_compatible(self, engine):
        assert engine.predict("CT HEAD WITHOUT CNTRST", "MRI BRAIN WITHOUT CONTRAST") is True

    def test_dxa_ct_incompatible(self, engine):
        assert engine.predict("DXA (Hip/Spine Only)", "CT CHEST WITHOUT CNTRST") is False

    def test_dxa_dxa_compatible(self, engine):
        assert engine.predict("DXA (Hip/Spine Only)", "DXA (Hip/Spine Only)") is True

    def test_mammo_us_compatible_for_breast(self, engine):
        assert engine.predict("MAM screen BI with tomo", "US BREAST LEFT, LIMITED") is True

    def test_xr_us_incompatible(self, engine):
        assert engine.predict("XR Chest 1V Frontal Only", "US ABDOMINAL") is False

    def test_mammo_ct_chest_incompatible(self, engine):
        assert engine.predict("MAMMOGRAPHY SCREENING BILATERAL", "CT CHEST WITH CNTRST") is False

    def test_pet_ct_compatible(self, engine):
        assert engine.predict("PET/CT skull to thigh sbq/F18", "CT CHEST WITH CNTRST") is True

    def test_echo_ct_chest_blocked_by_conditional(self, engine):
        # Cardiac-chest adjacency requires CT/MRI/PET on both sides; ECHO
        # must therefore not adjoin a CT chest.
        assert engine.predict("ECHO 2D Mmode transthorac TTE", "CT CHEST WITHOUT CNTRST") is False

    def test_ct_coronary_ct_chest_passes_conditional(self, engine):
        assert engine.predict("CT angio coronary artery", "CT CHEST WITHOUT CNTRST") is True


class TestExcludePatternsBugfix:
    """Locks in the fix that exclude_patterns mask only the excluded
    substring — they no longer poison unrelated keywords for the same
    region.
    """

    def test_brain_keyword_survives_neck_exclude(self, config):
        # "MRI BRAIN AND HEAD AND NECK" contains the brain keyword
        # ' BRAIN' AND the brain exclude pattern 'HEAD AND NECK'. Brain must
        # still be detected because BRAIN is unambiguous.
        regions = extract_body_regions(
            "MRI BRAIN AND HEAD AND NECK CONTRAST", config["body_regions"]
        )
        assert "brain" in regions
        assert "neck" in regions

    def test_head_alone_with_neck_phrase_still_excluded(self, config):
        # "head and neck" without an unambiguous brain keyword must NOT
        # produce brain.
        regions = extract_body_regions(
            "US head and neck (soft tissue)", config["body_regions"]
        )
        assert "brain" not in regions
        assert "neck" in regions
