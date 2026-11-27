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
