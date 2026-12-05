import numpy as np
import pytest
from conftest import make_synth_df
from fraudexp.cv import make_folds, save_folds, load_folds, validate_folds, fold_indices, FoldIntegrityError


def test_folds_deterministic_stratified_and_complete(base_cfg, tmp_path):
    df = make_synth_df(2003, 61, seed=9)
    f1 = make_folds(df.row_id, df.Class, base_cfg)
    f2 = make_folds(df.row_id, df.Class, base_cfg)
    assert f1.equals(f2)
    info = validate_folds(f1, df.row_id, df.Class, base_cfg)
    assert max(info["fold_positives"]) - min(info["fold_positives"]) <= 1
    seen = np.concatenate([fold_indices(f1, k)[1] for k in range(5)])
    assert np.array_equal(np.sort(seen), np.arange(2003))         # each row validated exactly once
    for k in range(5):
        tr, va = fold_indices(f1, k)
        assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == 2003


def test_fold_file_written_once_and_checked(base_cfg, tmp_path):
    df = make_synth_df(1000, 30, seed=10)
    f = make_folds(df.row_id, df.Class, base_cfg)
    p = tmp_path / "cv_folds.csv"
    save_folds(f, p)
    with pytest.raises(FileExistsError):
        save_folds(f, p)
    load_folds(p, df.row_id, df.Class, base_cfg)
    with pytest.raises(FoldIntegrityError):
        load_folds(p, df.row_id.to_numpy()[::-1], df.Class.to_numpy()[::-1], base_cfg)
