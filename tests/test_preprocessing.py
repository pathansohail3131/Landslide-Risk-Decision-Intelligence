from src.data.load import build_modeling_frame
from src.preprocessing.pipeline import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    build_onehot_only_preprocessor,
    build_scale_onehot_preprocessor,
    cast_native_categorical,
    get_category_levels,
)


def test_category_levels_cover_full_dataset():
    model_df, _metadata_df, _qc = build_modeling_frame()
    levels = get_category_levels(model_df)
    assert set(levels.keys()) == set(CATEGORICAL_COLS)
    for col in CATEGORICAL_COLS:
        assert set(model_df[col].astype(int).unique()) <= set(levels[col])


def test_cast_native_categorical_produces_valid_categories_no_nan():
    model_df, _metadata_df, _qc = build_modeling_frame()
    levels = get_category_levels(model_df)
    cast = cast_native_categorical(model_df[FEATURE_COLS], levels)
    for col in CATEGORICAL_COLS:
        assert cast[col].isna().sum() == 0


def test_scale_onehot_preprocessor_fit_transform_shape():
    model_df, _metadata_df, _qc = build_modeling_frame()
    pre = build_scale_onehot_preprocessor()
    Xt = pre.fit_transform(model_df[FEATURE_COLS])
    assert Xt.shape[0] == model_df.shape[0]
    assert Xt.shape[1] > len(FEATURE_COLS)  # one-hot expands categorical columns


def test_onehot_only_preprocessor_handles_unseen_category_gracefully():
    model_df, _metadata_df, _qc = build_modeling_frame()
    pre = build_onehot_only_preprocessor()
    train = model_df.iloc[:100]
    test = model_df.iloc[100:200]
    pre.fit(train[FEATURE_COLS])
    # should not raise even if `test` contains a category unseen in `train`
    Xt = pre.transform(test[FEATURE_COLS])
    assert Xt.shape[0] == len(test)
