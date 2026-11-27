import os
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import tree
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc, confusion_matrix,f1_score, matthews_corrcoef, precision_score, recall_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)



# 1. Load the data

df = pd.read_csv("go_13x13_features.csv")
print("Raw dataset :", df.shape)

df = df.drop(columns=["board_size", "komi", "handicap"])

df = df[df["nb_moves"] >= 90].copy()

df["black_wins"] = (df["winner"] == "B").astype(int)
df.to_csv("go_13x13_processed.csv", index=False)
print("Processed dataset :", df.shape, "-> saved to go_13x13_processed.csv")
print("Class distribution :\n", df["black_wins"].value_counts(normalize=True).round(3))


AGENTS = ["black_agent", "white_agent"]  # which AI plays Black / White

# 2. Features

def board_features(suffix):
    return [f"b_captures_{suffix}", f"w_captures_{suffix}",
            f"b_territory_{suffix}", f"w_territory_{suffix}",
            f"score_diff_{suffix}"]


MAIN_FEATURES = board_features("m60")  



# 3. Hold-out split
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["black_wins"], random_state=42)
y_train = train_df["black_wins"].values
y_test = test_df["black_wins"].values
print(f"\nTraining set : {len(train_df)} games | Test set : {len(test_df)} games")


def prepare(train, test, numeric_cols):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.fit(train[AGENTS])
    parts_train = [pd.DataFrame(encoder.transform(train[AGENTS]), columns=encoder.get_feature_names_out())]
    parts_test = [pd.DataFrame(encoder.transform(test[AGENTS]), columns=encoder.get_feature_names_out())]
    if numeric_cols:
        scaler = StandardScaler().fit(train[numeric_cols])
        parts_train.append(pd.DataFrame(scaler.transform(train[numeric_cols]), columns=numeric_cols))
        parts_test.append(pd.DataFrame(scaler.transform(test[numeric_cols]), columns=numeric_cols))
    return pd.concat(parts_train, axis=1), pd.concat(parts_test, axis=1)


X_train, X_test = prepare(train_df, test_df, MAIN_FEATURES)
print("Number of features after encoding :", X_train.shape[1])

baseline = max(y_test.mean(), 1 - y_test.mean())
print(f"Baseline accuracy (always 'White wins') : {baseline:.3f}")

