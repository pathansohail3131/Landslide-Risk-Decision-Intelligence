import os

base = r"D:\MMDIS"
folders = [
    r"models\splits",
    r"models\pipelines",
    r"models\base\random_forest",
    r"models\base\xgboost",
    r"models\base\catboost",
    r"models\base\svm",
    r"models\base\ann",
    r"models\oof",
    r"models\meta",
    r"results\metrics",
    r"results\shap",
    r"results\figures",
    r"gis_output\risk_raster",
    r"gis_output\interactive_map",
    r"notebooks",
    r"report",
]

for f in folders:
    path = os.path.join(base, f)
    os.makedirs(path, exist_ok=True)
    print("Created:", path)