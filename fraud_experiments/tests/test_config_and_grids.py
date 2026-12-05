import copy
from fraudexp.config import config_hash
from fraudexp.grids import enumerate_candidates, candidate_counts


def test_sixty_candidates_with_unequal_counts(base_cfg):
    c = enumerate_candidates(base_cfg)
    counts = candidate_counts(c)
    assert len(c) == 60 and len({x.candidate_id for x in c}) == 60
    assert counts == {"C1": 4, "C2": 4, "C3": 12, "C4": 4, "C5": 4, "C6": 12, "C7": 4, "C8": 4, "C9": 12}
    assert len(c) * base_cfg["cv"]["n_splits"] == 300


def test_same_four_classifier_settings_for_every_strategy(base_cfg):
    c = enumerate_candidates(base_cfg)
    for clf in ("LR", "RF", "XGB"):
        sets = {}
        for x in c:
            if x.classifier == clf:
                sets.setdefault(x.strategy, set()).add(tuple(sorted(x.params.items(), key=str)))
        assert sets["none"] == sets["class_weight"] == sets["smote"] and len(sets["none"]) == 4


def test_simplest_first_order(base_cfg):
    c = [x for x in enumerate_candidates(base_cfg) if x.config_id == "C6"]
    assert [x.order for x in c] == list(range(12))
    assert c[0].params == {"max_depth": 12, "min_samples_leaf": 5} and c[0].smote_ratio == 0.1
    assert c[2].smote_ratio == 1.0 and c[3].params == {"max_depth": 12, "min_samples_leaf": 1}
    assert c[-1].params == {"max_depth": None, "min_samples_leaf": 1} and c[-1].smote_ratio == 1.0
    lr = [x.params["C"] for x in enumerate_candidates(base_cfg) if x.config_id == "C1"]
    assert lr == [0.01, 0.1, 1, 10]


def test_fallback_drops_ratio_for_all_smote_configs(base_cfg):
    c = enumerate_candidates(base_cfg, drop_ratios=(1.0,))
    assert candidate_counts(c) == {"C1": 4, "C2": 4, "C3": 8, "C4": 4, "C5": 4, "C6": 8, "C7": 4, "C8": 4, "C9": 8}


def test_config_hash_tracks_scientific_settings_only(base_cfg):
    h = config_hash(base_cfg)
    c2 = copy.deepcopy(base_cfg); c2["authorized_to_train_on_real_data"] = True; c2["paths"]["output_dir"] = "x"
    assert config_hash(c2) == h
    c3 = copy.deepcopy(base_cfg); c3["classifiers"]["LR"]["grid_simplest_first"][0]["C"] = 0.02
    assert config_hash(c3) != h


def test_config_matches_methodology(base_cfg):
    assert isinstance(base_cfg["authorized_to_train_on_real_data"], bool)
    assert base_cfg["classifiers"]["RF"]["fixed"]["n_estimators"] == 100
    assert base_cfg["classifiers"]["XGB"]["fixed"]["n_estimators"] == 300
    assert base_cfg["smote"]["k_neighbors"] == 5
    assert base_cfg["cv"] == {"n_splits": 5, "shuffle": True, "random_state": 42}
    assert base_cfg["selection"]["tie_tolerance"] == 0.001
    assert base_cfg["reproducibility"]["prob_abs_tolerance"] == 1e-6
    assert base_cfg["reproducibility"]["metric_abs_tolerance"] == 1e-4


def test_candidate_ids_stable_under_fallback(base_cfg):
    full = {c.candidate_id: c for c in enumerate_candidates(base_cfg)}
    fb = enumerate_candidates(base_cfg, drop_ratios=(1.0,))
    for c in fb:
        f = full[c.candidate_id]
        assert (f.params, f.smote_ratio, f.order) == (c.params, c.smote_ratio, c.order)
    dropped = set(full) - {c.candidate_id for c in fb}
    assert len(dropped) == 12 and all(full[d].smote_ratio == 1.0 for d in dropped)
