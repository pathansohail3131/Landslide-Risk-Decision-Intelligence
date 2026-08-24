from sklearn.model_selection import train_test_split
import pandas as pd

model_df = pd.read_csv(r"D:\MMDIS\models\model_df_day1.csv")

X = model_df.drop(columns=["label"])   # row_id stays IN here — we need it for tracking, will exclude from actual model input later
y = model_df["label"]

# --- Stratified 80/20 split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("X_train:", X_train.shape, " X_test:", X_test.shape)
print("\nTrain label distribution:\n", y_train.value_counts())
print("\nTest label distribution:\n", y_test.value_counts())

# --- Verify stratification held the ~10.85:1 ratio in both sets ---
train_ratio = y_train.value_counts()[0] / y_train.value_counts()[1]
test_ratio = y_test.value_counts()[0] / y_test.value_counts()[1]
print(f"\nTrain neg:pos ratio: {train_ratio:.2f}")
print(f"Test neg:pos ratio: {test_ratio:.2f}")

assert abs(train_ratio - test_ratio) < 0.5, "Stratification failed — ratios differ too much"

# --- Save row_id lists (NOT the data itself) as the canonical split reference ---
split_record = pd.DataFrame({
    "row_id": pd.concat([X_train["row_id"], X_test["row_id"]]).values,
    "split": ["train"] * len(X_train) + ["test"] * len(X_test)
})
split_record.to_csv(r"D:\MMDIS\models\splits\train_test_split.csv", index=False)

print("\nSaved split record:", split_record.shape)
print(split_record["split"].value_counts())