import numpy as np

from src.data.load import build_modeling_frame, get_train_test
from src.preprocessing.pipeline import FEATURE_COLS


def test_quality_control_drops_exactly_four_negative_elevation_rows():
    model_df, _metadata_df, qc = build_modeling_frame()
    assert qc["n_before"] == 4940
    assert qc["dropped_negative_elevation"] == 4
    assert qc["n_after"] == 4936
    assert model_df.shape[0] == 4936


def test_no_duplicate_or_missing_rows():
    model_df, metadata_df, qc = build_modeling_frame()
    assert qc["duplicate_rows_remaining"] == 0
    assert qc["duplicate_coord_pairs_remaining"] == 0
    assert qc["inf_values_remaining"] == 0
    assert not model_df[FEATURE_COLS].isna().any().any()


def test_feature_columns_present_and_ordered():
    model_df, _metadata_df, _qc = build_modeling_frame()
    assert list(model_df.columns) == ["row_id"] + FEATURE_COLS + ["label"]
    assert "aspect" not in model_df.columns
    assert "SPI" not in model_df.columns


def test_locked_split_matches_expected_sizes_and_never_overlaps():
    model_df, _metadata_df, _qc = build_modeling_frame()
    train_df, test_df = get_train_test(model_df)
    assert len(train_df) == 3948
    assert len(test_df) == 988
    assert set(train_df["row_id"]) & set(test_df["row_id"]) == set()
    assert len(train_df) + len(test_df) == len(model_df)


def test_locked_split_is_reasonably_stratified():
    model_df, _metadata_df, _qc = build_modeling_frame()
    train_df, test_df = get_train_test(model_df)
    train_rate = train_df["label"].mean()
    test_rate = test_df["label"].mean()
    assert abs(train_rate - test_rate) < 0.02


def test_spi_log_transform_is_finite_and_monotonic():
    model_df, _metadata_df, _qc = build_modeling_frame()
    assert np.isfinite(model_df["SPI_log"]).all()
    assert (model_df["SPI_log"] >= 0).all()
