import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import tree
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from exploration import run_exploration

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

df = pd.read_csv("go_13x13_features.csv")
print("Raw dataset :", df.shape)

run_exploration(df, Path("results"), Path("figures"))
plt.style.use("default")

df = df.drop(columns=["board_size", "komi", "handicap"])
df = df[df["nb_moves"] >= 90].copy()
df["black_wins"] = (df["winner"] == "B").astype(int)
df.to_csv("go_13x13_processed.csv", index=False)
print("Processed dataset :", df.shape, "are saved to go_13x13_processed.csv")
print("Class distribution :\n", df["black_wins"].value_counts(normalize=True).round(3))


# 1. Features


AGENTS = ["black_agent", "white_agent"]


def board_features(suffix):
    return [f"b_captures_{suffix}", f"w_captures_{suffix}",
            f"b_territory_{suffix}", f"w_territory_{suffix}",
            f"score_diff_{suffix}"]


MAIN_FEATURES = board_features("m60")


# 2. Hold-out split


train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["black_wins"],
                                     random_state=42)
X_train = train_df[AGENTS + MAIN_FEATURES]
X_test = test_df[AGENTS + MAIN_FEATURES]
y_train = train_df["black_wins"]
y_test = test_df["black_wins"]
print(f"\nTraining set : {len(train_df)} games and Test set : {len(test_df)} games")


def prepare(numeric_cols):
    transformers = [
        ("agents", OneHotEncoder(handle_unknown="ignore", sparse_output=False), AGENTS),
    ]
    if numeric_cols:
        transformers.append(("board", StandardScaler(), numeric_cols))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


majority_class = y_train.value_counts().idxmax()
baseline = y_test.eq(majority_class).mean()
majority_name = ["White wins", "Black wins"][majority_class]
print(f"Baseline accuracy (always '{majority_name}') : {baseline:.3f}")


# 3. Hyperparameter tuning


skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Decision Tree": (DecisionTreeClassifier(random_state=42),
                      {"max_depth": [2, 3, 4, 5, 6, 8, 10, 15, 20, None],
                       "min_samples_leaf": [1, 10, 20, 50]}),
    "KNN": (KNeighborsClassifier(),
            {"n_neighbors": [1, 3, 5, 11, 21, 31, 51, 75, 101],
             "metric": ["euclidean", "manhattan"]}),
    "SVM": (SVC(random_state=42),
            {"kernel": ["linear", "rbf"], "C": [0.1, 1, 10]}),
}

best_models, searches = {}, {}
print("\n GRID SEARCH (5-fold stratified CV, accuracy) ")
for name, (model, grid) in models.items():
    pipeline = Pipeline([("prepare", prepare(MAIN_FEATURES)), ("model", model)])
    pipeline_grid = {f"model__{key}": values for key, values in grid.items()}
    search = GridSearchCV(pipeline, pipeline_grid, cv=skf, scoring="accuracy",
                          return_train_score=True, n_jobs=-1)
    search.fit(X_train, y_train)
    best_models[name] = search.best_estimator_
    searches[name] = search
    print(f"{name:14s} best params = {search.best_params_} with "
          f"CV accuracy = {search.best_score_:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

res = pd.DataFrame(searches["Decision Tree"].cv_results_)
best_leaf = searches["Decision Tree"].best_params_["model__min_samples_leaf"]
for leaf, style in [(1, "-"), (best_leaf, "--")]:
    sub = res[res["param_model__min_samples_leaf"] == leaf]
    depths = [str(d) for d in sub["param_model__max_depth"]]
    axes[0].plot(depths, sub["mean_train_score"], style, marker="o", color="tab:blue",
                 label=f"Training (min_samples_leaf={leaf})")
    axes[0].plot(depths, sub["mean_test_score"], style, marker="o", color="tab:orange",
                 label=f"Validation (min_samples_leaf={leaf})")
axes[0].set_xlabel("max_depth")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("Decision Tree: choosing the depth")
axes[0].legend()
axes[0].grid(alpha=0.3)

res = pd.DataFrame(searches["KNN"].cv_results_)
best_metric = searches["KNN"].best_params_["model__metric"]
res = res[res["param_model__metric"] == best_metric]
axes[1].plot(res["param_model__n_neighbors"], res["mean_train_score"], marker="o", label="Training accuracy")
axes[1].plot(res["param_model__n_neighbors"], res["mean_test_score"], marker="o", label="Validation accuracy")
axes[1].set_xlabel("k (number of neighbours)")
axes[1].set_title(f"KNN: choosing k ({best_metric} distance)")
axes[1].legend()
axes[1].grid(alpha=0.3)
fig.savefig("figures/tuning_curves.png", dpi=150, bbox_inches="tight")
plt.close(fig)

res = pd.DataFrame(searches["SVM"].cv_results_)
print("\nSVM - validation accuracy for each kernel and C :")
print(res.pivot(index="param_model__kernel", columns="param_model__C", values="mean_test_score").round(3))


# 4. Evaluation on the test set


rows, roc_data = [], {}
for name, model in best_models.items():
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)
    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_data[name] = (fpr, tpr, auc(fpr, tpr))

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "specificity": tn / (tn + fp),
        "mcc": matthews_corrcoef(y_test, y_pred),
        "roc_auc": roc_data[name][2],
    })

metrics_df = pd.DataFrame(rows).set_index("model").round(3)
print("\n TEST SET RESULTS (positive class = Black wins) ")
print(metrics_df)
metrics_df.to_csv("results/test_metrics.csv")

fig, axes = plt.subplots(1, 3, figsize=(19, 5))
for ax, (name, model) in zip(axes, best_models.items()):
    cm = confusion_matrix(y_test, model.predict(X_test), labels=[1, 0])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                  display_labels=["Black wins (1)", "White wins (0)"])
    disp.plot(cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(name)
fig.suptitle("Confusion matrices (test set)")
fig.tight_layout()
fig.savefig("figures/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close(fig)

plt.figure(figsize=(8, 6))
for name, (fpr, tpr, roc_auc) in roc_data.items():
    plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random Guess (AUC = 0.5)")
plt.xlabel("False Positive Rate (FPR)", fontsize=12)
plt.ylabel("True Positive Rate (TPR)", fontsize=12)
plt.title("ROC Curve and AUC (test set)", fontsize=14)
plt.legend(loc="lower right", fontsize=11)
plt.grid(alpha=0.3)
plt.savefig("figures/roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()


# 5. Overfitting check


check = pd.DataFrame({
    "Training Accuracy": [accuracy_score(y_train, m.predict(X_train)) for m in best_models.values()],
    "Test Accuracy": [accuracy_score(y_test, m.predict(X_test)) for m in best_models.values()],
}, index=list(best_models)).round(3)
check["Gap"] = (check["Training Accuracy"] - check["Test Accuracy"]).round(3)
check["Overfitting Symptoms"] = check["Gap"] > 0.10
print("\n OVERFITTING CHECK ")
print(check)


# 6. Look inside the Decision Tree


decision_tree = best_models["Decision Tree"]
dt = decision_tree.named_steps["model"]
feature_names = decision_tree.named_steps["prepare"].get_feature_names_out()
plt.figure(figsize=(22, 9))
tree.plot_tree(dt, max_depth=2, filled=True, rounded=True, fontsize=9,
               feature_names=list(feature_names),
               class_names=["White wins", "Black wins"])
plt.title("Best Decision Tree (first 3 levels)")
plt.savefig("figures/decision_tree.png", dpi=150, bbox_inches="tight")
plt.close()

importances = pd.Series(dt.feature_importances_, index=feature_names)
importances = importances.sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 5))
importances[::-1].plot.barh()
plt.title("Decision Tree - 10 most important features")
plt.savefig("figures/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nDecision Tree - most important features :")
print(importances.round(3))


# 7. Model selection with cross-validation


FEATURE_SETS = {
    "AIs only": [],
    "AIs + move 30": board_features("m30"),
    "AIs + move 60": board_features("m60"),
    "AIs + move 90": board_features("m90"),
}
print("\n CROSS-VALIDATION PER FEATURE SET (mean accuracy, std) ")
cv_rows = []
for set_name, cols in FEATURE_SETS.items():
    X_set = train_df[AGENTS + cols]
    for name, model in best_models.items():
        candidate = clone(model).set_params(prepare=prepare(cols))
        scores = cross_val_score(candidate, X_set, y_train, cv=skf, scoring="accuracy", n_jobs=-1)
        cv_rows.append({"feature_set": set_name, "model": name,
                        "mean": scores.mean(), "std": scores.std()})
        print(f"{set_name:22s} {name:14s} : Mean Accuracy = {scores.mean():.3f}, "
              f"Std = {scores.std():.3f}")

cv_df = pd.DataFrame(cv_rows)
cv_df.to_csv("results/cv_by_feature_set.csv", index=False)

plt.figure(figsize=(10, 5))
for name in best_models:
    sub = cv_df[cv_df["model"] == name]
    plt.errorbar(sub["feature_set"], sub["mean"], yerr=sub["std"], marker="o",
                 capsize=4, label=name)
plt.axhline(baseline, color="grey", linestyle="--", label="Baseline (majority class)")
plt.ylabel("Mean CV accuracy (5 folds)")
plt.title("How predictable is the winner as the game goes on?")
plt.xticks(rotation=15)
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("figures/accuracy_by_feature_set.png", dpi=150, bbox_inches="tight")
plt.close()

main = cv_df[cv_df["feature_set"] == "AIs + move 60"].set_index("model")
print(f"\nBest Model (AIs + move 60) : {main['mean'].idxmax()}")
print("Figures saved in figures and tables saved in results")
