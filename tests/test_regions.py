"""Body-region taxonomy tests, including the borderline pairs that drive
most of the residual error on the public split."""

import pytest

from app.description_parser import extract_body_regions


class TestBodyRegionExtraction:
    def test_brain_from_head(self, config):
        regions = extract_body_regions("CT HEAD WITHOUT CNTRST", config["body_regions"])
        assert "brain" in regions

    def test_brain_from_brain(self, config):
        regions = extract_body_regions("MRI BRAIN WITHOUT CONTRAST", config["body_regions"])
        assert "brain" in regions

    def test_chest(self, config):
        regions = extract_body_regions("CT CHEST WITH CNTRST", config["body_regions"])
        assert "chest" in regions

    def test_breast_from_mammo(self, config):
        regions = extract_body_regions("MAMMOGRAPHY SCREENING BILATERAL", config["body_regions"])
        assert "breast" in regions

    def test_breast_from_mam(self, config):
        regions = extract_body_regions("MAM screen BI with tomo", config["body_regions"])
        assert "breast" in regions

    def test_abdomen_pelvis_combined(self, config):
        regions = extract_body_regions("CT abdomen pelvis w con", config["body_regions"])
        assert "abdomen" in regions
        assert "pelvis" in regions

    def test_abd_pel_underscore_variant(self, config):
        regions = extract_body_regions("CT ABD_PEL WITH CNTRST", config["body_regions"])
        assert "abdomen" in regions
        assert "pelvis" in regions

    def test_abd_slash_pel_variant(self, config):
        regions = extract_body_regions("CT ABD/PEL WITH CNTRST", config["body_regions"])
        assert "abdomen" in regions
        assert "pelvis" in regions

    def test_cardiac_from_echo(self, config):
        regions = extract_body_regions("ECHO 2D Mmode transthorac TTE", config["body_regions"])
        assert "cardiac" in regions

    def test_cardiac_from_coronary(self, config):
        regions = extract_body_regions("CT angio coronary artery", config["body_regions"])
        assert "cardiac" in regions

    def test_carotid(self, config):
        regions = extract_body_regions("CT angio carotid", config["body_regions"])
        assert "carotid" in regions

    def test_spine_cervical(self, config):
        regions = extract_body_regions("MRI cervical spine wo con", config["body_regions"])
        assert "spine_c" in regions

    def test_spine_lumbar(self, config):
        regions = extract_body_regions("MRI lumbar spine wo con", config["body_regions"])
        assert "spine_l" in regions

    def test_spine_thoracic(self, config):
        regions = extract_body_regions("MRI thoracic spine wo con", config["body_regions"])
        assert "spine_t" in regions

    def test_eeg_is_neuro(self, config):
        regions = extract_body_regions("NE EEG Request", config["body_regions"])
        assert "neuro" in regions

    def test_scoliosis_is_thoracic_and_lumbar_spine(self, config):
        # Scoliosis surveys image the full spine, so both thoracic and
        # lumbar spine must be detected.
        regions = extract_body_regions(
            "XR scoliosis srvy 2 or 3 views", config["body_regions"]
        )
        assert "spine_t" in regions
        assert "spine_l" in regions

    def test_enterography_is_abdomen(self, config):
        regions = extract_body_regions("MRI enterography", config["body_regions"])
        assert "abdomen" in regions

    def test_ffr_is_cardiac(self, config):
        regions = extract_body_regions("CT FFR", config["body_regions"])
        assert "cardiac" in regions

    def test_transcranial_not_brain(self, config):
        regions = extract_body_regions("VAS transcranial doppler", config["body_regions"])
        assert "brain" not in regions
        assert "vascular_head" in regions

    def test_pulmonary_perfusion_is_chest(self, config):
        regions = extract_body_regions("NM pul perfusion", config["body_regions"])
        assert "chest" in regions
        assert "brain" not in regions

    def test_esophagram_is_gi_not_abdomen(self, config):
        # Esophagram is upper GI, not abdomen. The 'gi' region exists
        # specifically to keep these out of abdomen.
        regions = extract_body_regions("ESOPHAGRAM", config["body_regions"])
        assert "gi" in regions
        assert "abdomen" not in regions

    def test_barium_swallow_is_gi_not_abdomen(self, config):
        regions = extract_body_regions(
            "Modified Barium ADULT [cookie]", config["body_regions"]
        )
        assert "gi" in regions
        assert "abdomen" not in regions

    def test_cookie_swallow_is_gi_not_abdomen(self, config):
        regions = extract_body_regions("COOKIE SWALLOW", config["body_regions"])
        assert "gi" in regions
        assert "abdomen" not in regions

    def test_cap_maps_to_chest_abdomen_pelvis(self, config):
        regions = extract_body_regions("CT CAP(Adult)", config["body_regions"])
        assert "chest" in regions
        assert "abdomen" in regions
        assert "pelvis" in regions

    def test_head_and_neck_not_brain(self, config):
        regions = extract_body_regions(
            "US head and neck (soft tissue)", config["body_regions"]
        )
        assert "brain" not in regions
        assert "neck" in regions

    def test_venous_extremity_is_vascular_leg(self, config):
        regions = extract_body_regions(
            "US VENOUS EXTREMITY BILATERAL", config["body_regions"]
        )
        assert "vascular_leg" in regions


class TestBorderlineRegionPairs:
    """Pairs that hover close to the precision threshold are explicitly
    pinned here so any future config change must also update tests."""

    def test_abdomen_pelvis_overlap(self, engine):
        assert engine.predict(
            "CT abdomen pelvis w con", "CT ABDOMEN WITH CNTRST"
        ) is True

    def test_carotid_neck_overlap(self, engine):
        assert engine.predict(
            "CT angio carotid", "CT SOFT TISSUE NECK WI"
        ) is True

    def test_chest_thorax_same_region(self, engine):
        assert engine.predict(
            "CT CHEST WITH CNTRST", "CT CHEST WITHOUT CNTRST"
        ) is True

    def test_chest_breast_not_overlapping(self, engine):
        assert engine.predict(
            "CT CHEST WITH CNTRST", "MAMMOGRAPHY SCREENING BILATERAL"
        ) is False

    def test_head_brain_same_region(self, engine):
        assert engine.predict(
            "CT HEAD WITHOUT CNTRST", "MRI BRAIN WITHOUT CONTRAST"
        ) is True

    def test_echo_chest_blocked(self, engine):
        assert engine.predict(
            "ECHO 2D Mmode transthorac TTE", "CT CHEST WITHOUT CNTRST"
        ) is False

    def test_ct_cardiac_ct_chest_passes(self, engine):
        assert engine.predict(
            "CT angio coronary artery", "CT CHEST WITHOUT CNTRST"
        ) is True

    def test_carotid_brain_not_adjacent(self, engine):
        # Neck-spine_c, prostate-pelvis, spine_l-spine_s and
        # carotid<->brain were intentionally left out of unconditional
        # adjacency because their public-split precision is not high
        # enough to defend on a held-out vocabulary.
        assert engine.predict("CT angio carotid", "CT angio head") is False

    def test_thoracic_spine_xr_chest_blocked(self, engine):
        # spine_t<->chest is gated to CT/MRI; XR is intentionally excluded.
        assert engine.predict(
            "MRI thoracic spine wo con", "CHEST 2 VIEW FRONTAL & LATRL"
        ) is False

    def test_thoracic_spine_ct_chest_passes(self, engine):
        assert engine.predict(
            "MRI thoracic spine wo con", "CT CHEST WITHOUT CNTRST"
        ) is True

    def test_head_chest_not_overlapping(self, engine):
        assert engine.predict(
            "CT HEAD WITHOUT CNTRST", "CT CHEST WITH CNTRST"
        ) is False

    def test_eeg_brain_not_adjacent(self, engine):
        assert engine.predict(
            "NE EEG Request", "MRI BRAIN WITHOUT CONTRAST"
        ) is False

    def test_abd_pel_variant_matching(self, engine):
        assert engine.predict(
            "CT ABD_PEL WITH CNTRST", "CT abdomen pelvis w con"
        ) is True

    def test_abdomen_only_vs_pelvis_only(self, engine):
        assert engine.predict(
            "CT ABDOMEN WITH CNTRST", "US PELVIC AND ENDOVAGINAL"
        ) is False

    def test_abd_pel_vs_pelvis_only(self, engine):
        assert engine.predict(
            "CT ABD/PEL WITH CNTRST", "US PELVIC AND ENDOVAGINAL"
        ) is True

    def test_petct_skull_to_thigh_chest_relevant(self, engine):
        assert engine.predict(
            "PET/CT skull to thigh sbq/F18", "CT CHEST WITH CNTRST"
        ) is True

    def test_bone_scan_ct_chest_relevant(self, engine):
        # Bone scan vs cross-sectional torso imaging is the routine
        # oncology-staging co-read.
        assert engine.predict("Bone Scan", "CT CHEST WITHOUT CNTRST") is True

    def test_bone_scan_xr_chest_blocked(self, engine):
        # Bone scan vs plain XR chest is intentionally blocked — the
        # bone_scan<->chest adjacency is gated to cross-sectional/nuclear
        # modalities.
        assert engine.predict("Bone Scan", "XR Chest 1V Frontal Only") is False

    def test_bone_scan_mri_abdomen_blocked(self, engine):
        # MRI abdomen is liver/biliary/pancreas territory, not bone-staging,
        # so the bone_scan<->abdomen adjacency excludes MRI.
        assert engine.predict("Bone Scan", "MRI abdomen wo/w con") is False

    def test_bone_scan_ct_abdomen_relevant(self, engine):
        assert engine.predict("Bone Scan", "CT abdomen pelvis w con") is True

    def test_bone_scan_wholebody_pet_relevant(self, engine):
        assert engine.predict(
            "Bone Scan", "PET/CT skull to thigh sbq/F18"
        ) is True

    def test_esophagram_ct_chest_relevant(self, engine):
        # gi<->chest conditional adjacency; both XR and CT are gated in.
        assert engine.predict(
            "XR esophagram with air", "CT CHEST WITHOUT CNTRST"
        ) is True

    def test_petct_skull_to_thigh_esophagram_blocked(self, engine):
        # gi is not in the whole-body partner set: a barium swallow is not
        # a typical co-read of a staging PET/CT.
        assert engine.predict(
            "PET/CT skull to thigh sbq/F18", "Modified Barium ADULT [cookie]"
        ) is False
