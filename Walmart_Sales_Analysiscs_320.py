import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. Metric
# ============================================================

def rmse(y_true, y_pred):
    y_true = y_true.astype(float)
    y_pred = y_pred.astype(float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


# ============================================================
# 2. Plot helper
# ============================================================

def save_plot(filename):
    os.makedirs("plots", exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join("plots", filename), dpi=200, bbox_inches="tight")
    plt.close()


# ============================================================
# 3. Load data
# ============================================================

def load_walmart(data_dir):
    train = pd.read_csv(os.path.join(data_dir, "train.csv"), parse_dates=["Date"])
    test = pd.read_csv(os.path.join(data_dir, "test.csv"), parse_dates=["Date"])
    features = pd.read_csv(os.path.join(data_dir, "features.csv"), parse_dates=["Date"])
    stores = pd.read_csv(os.path.join(data_dir, "stores.csv"))

    if "IsHoliday" in features.columns:
        features = features.drop(columns=["IsHoliday"])

    train_df = (
        train.merge(features, on=["Store", "Date"], how="left")
             .merge(stores, on="Store", how="left")
    )
    test_df = (
        test.merge(features, on=["Store", "Date"], how="left")
            .merge(stores, on="Store", how="left")
    )

    return train_df, test_df


def add_time_features(df):
    df = df.copy()
    df["Year"] = df["Date"].dt.year.astype(int)
    df["Month"] = df["Date"].dt.month.astype(int)
    df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
    return df


def fill_missing(train_df, df):
    df = df.copy()

    markdown_cols = [c for c in train_df.columns if c.startswith("MarkDown")]
    for c in markdown_cols:
        if c in df.columns:
            df[c] = df[c].fillna(0.0)

    numeric_cols = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]
    for c in numeric_cols:
        if c in train_df.columns and c in df.columns:
            df[c] = df[c].fillna(train_df[c].median())

    if "IsHoliday" in df.columns:
        df["IsHoliday"] = df["IsHoliday"].astype(int)

    return df


def time_split(df, cutoff_date):
    cutoff = pd.to_datetime(cutoff_date)
    train_part = df[df["Date"] < cutoff].copy()
    val_part = df[df["Date"] >= cutoff].copy()
    return train_part, val_part


# ============================================================
# 4. Baselines
# ============================================================

def baseline_store_dept_mean(train_part, df):
    group_means = train_part.groupby(["Store", "Dept"])["Weekly_Sales"].mean()
    global_mean = float(train_part["Weekly_Sales"].mean())

    preds = []
    for _, row in df.iterrows():
        key = (row["Store"], row["Dept"])
        preds.append(float(group_means.get(key, global_mean)))
    return np.array(preds, dtype=float)


def baseline_store_dept_week(train_part, df):
    means_sdw = train_part.groupby(["Store", "Dept", "Week"])["Weekly_Sales"].mean()
    means_sd = train_part.groupby(["Store", "Dept"])["Weekly_Sales"].mean()
    global_mean = float(train_part["Weekly_Sales"].mean())

    preds = []
    for _, row in df.iterrows():
        key1 = (row["Store"], row["Dept"], row["Week"])
        key2 = (row["Store"], row["Dept"])

        if key1 in means_sdw.index:
            preds.append(float(means_sdw.loc[key1]))
        elif key2 in means_sd.index:
            preds.append(float(means_sd.loc[key2]))
        else:
            preds.append(global_mean)

    return np.array(preds, dtype=float)


# ============================================================
# 5. Simple feature matrix
# ============================================================

def build_feature_matrix(df):
    feature_cols = [
        "Store",
        "Dept",
        "Temperature",
        "Fuel_Price",
        "CPI",
        "Unemployment",
        "IsHoliday",
        "Year",
        "Month",
        "Week"
    ]
    return df[feature_cols].astype(float).to_numpy()


def add_intercept(X):
    return np.concatenate([np.ones((X.shape[0], 1)), X], axis=1)


# ============================================================
# 6. Linear regression
# ============================================================

def fit_linear_regression(X, y):
    A = X.T @ X
    b = X.T @ y

    try:
        w = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        w, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    return w


def predict_linear(X, w):
    return X @ w


# ============================================================
# 7. kNN regression
# ============================================================

def standardize_fit(X):
    mu = X.mean(axis=0)
    sigma = X.std(axis=0)
    sigma[sigma == 0] = 1.0
    return mu, sigma


def standardize_apply(X, mu, sigma):
    return (X - mu) / sigma


def knn_predict(X_train, y_train, X_test, k):
    preds = np.zeros(X_test.shape[0], dtype=float)

    for i in range(X_test.shape[0]):
        dists = np.sum((X_train - X_test[i]) ** 2, axis=1)
        idx = np.argpartition(dists, k - 1)[:k]
        preds[i] = float(np.mean(y_train[idx]))

    return preds


# ============================================================
# 8. Regression tree
# ============================================================

class RegressionTree:
    def __init__(self, max_depth=5, min_samples_split=200, min_samples_leaf=100):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self.is_leaf = True
        self.value = None
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None

    def fit(self, X, y, depth=0):
        self.value = float(np.mean(y))
        n, d = X.shape

        if depth >= self.max_depth or n < self.min_samples_split:
            self.is_leaf = True
            return

        best_feature = None
        best_threshold = None
        best_score = np.inf

        for j in range(d):
            thresholds = np.unique(np.quantile(X[:, j], [0.25, 0.5, 0.75]))

            for thr in thresholds:
                left_mask = X[:, j] <= thr
                right_mask = X[:, j] > thr

                n_left = np.sum(left_mask)
                n_right = np.sum(right_mask)

                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue

                y_left = y[left_mask]
                y_right = y[right_mask]

                mse_left = np.mean((y_left - np.mean(y_left)) ** 2)
                mse_right = np.mean((y_right - np.mean(y_right)) ** 2)
                weighted_mse = (n_left / n) * mse_left + (n_right / n) * mse_right

                if weighted_mse < best_score:
                    best_score = weighted_mse
                    best_feature = j
                    best_threshold = float(thr)

        if best_feature is None:
            self.is_leaf = True
            return

        self.is_leaf = False
        self.feature = best_feature
        self.threshold = best_threshold

        left_mask = X[:, self.feature] <= self.threshold
        right_mask = X[:, self.feature] > self.threshold

        self.left = RegressionTree(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf
        )
        self.right = RegressionTree(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf
        )

        self.left.fit(X[left_mask], y[left_mask], depth + 1)
        self.right.fit(X[right_mask], y[right_mask], depth + 1)

    def predict_one(self, x):
        if self.is_leaf:
            return self.value
        if x[self.feature] <= self.threshold:
            return self.left.predict_one(x)
        return self.right.predict_one(x)

    def predict(self, X):
        return np.array([self.predict_one(X[i]) for i in range(X.shape[0])], dtype=float)


# ============================================================
# 9. Random forest
# ============================================================

class RandomForestRegressorSimple:
    def __init__(
        self,
        n_trees=20,
        max_depth=5,
        min_samples_split=200,
        min_samples_leaf=100,
        sample_frac=0.5,
        seed=0
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.sample_frac = sample_frac
        self.rng = np.random.default_rng(seed)
        self.trees = []

    def fit(self, X, y):
        n = X.shape[0]
        boot_n = int(self.sample_frac * n)
        self.trees = []

        for _ in range(self.n_trees):
            idx = self.rng.choice(n, size=boot_n, replace=True)
            X_boot = X[idx]
            y_boot = y[idx]

            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf
            )
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)

    def predict(self, X):
        all_preds = np.zeros((len(self.trees), X.shape[0]), dtype=float)
        for i, tree in enumerate(self.trees):
            all_preds[i] = tree.predict(X)
        return np.mean(all_preds, axis=0)


# ============================================================
# 10. Main experiment
# ============================================================

def run():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "CSV Files")

    print("Loading data...")
    train_df, test_df = load_walmart(data_dir)

    train_df = add_time_features(train_df)
    test_df = add_time_features(test_df)

    train_df = fill_missing(train_df, train_df)
    test_df = fill_missing(train_df, test_df)

    train_part, val_part = time_split(train_df, "2012-01-01")

    y_train = train_part["Weekly_Sales"].to_numpy()
    y_val = val_part["Weekly_Sales"].to_numpy()

    print("\n--- Baselines ---")
    pred_base1 = baseline_store_dept_mean(train_part, val_part)
    rmse_base1 = rmse(y_val, pred_base1)
    print("Store-Dept mean RMSE:", rmse_base1)

    pred_base2 = baseline_store_dept_week(train_part, val_part)
    rmse_base2 = rmse(y_val, pred_base2)
    print("Store-Dept-Week mean RMSE:", rmse_base2)

    print("\n--- Feature Matrices ---")
    X_train = build_feature_matrix(train_part)
    X_val = build_feature_matrix(val_part)

    print("\n--- Linear Regression ---")
    X_train_lin = add_intercept(X_train)
    X_val_lin = add_intercept(X_val)

    w = fit_linear_regression(X_train_lin, y_train)
    pred_lin = predict_linear(X_val_lin, w)
    rmse_lin = rmse(y_val, pred_lin)
    print("Linear Regression RMSE:", rmse_lin)

    print("\n--- kNN Sweep (faster subsample) ---")
    mu, sigma = standardize_fit(X_train)
    X_train_std = standardize_apply(X_train, mu, sigma)
    X_val_std = standardize_apply(X_val, mu, sigma)

    rng = np.random.default_rng(0)

    # Smaller random subsets so kNN runs much faster
    knn_train_n = min(2000, X_train_std.shape[0])
    knn_val_n = min(200, X_val_std.shape[0])

    idx_train_knn = rng.choice(X_train_std.shape[0], size=knn_train_n, replace=False)
    idx_val_knn = rng.choice(X_val_std.shape[0], size=knn_val_n, replace=False)

    X_train_knn = X_train_std[idx_train_knn]
    y_train_knn = y_train[idx_train_knn]

    X_val_knn = X_val_std[idx_val_knn]
    y_val_knn = y_val[idx_val_knn]

    ks = [1, 5, 25, 50]
    knn_scores = []

    for k in ks:
        pred_knn = knn_predict(X_train_knn, y_train_knn, X_val_knn, k)
        score = rmse(y_val_knn, pred_knn)
        knn_scores.append(score)
        print(f"k = {k}, RMSE = {score:.2f} (subsample)")

    best_knn_rmse = min(knn_scores)

    print("\n--- Decision Tree Sweep ---")
    depths = [3, 5, 8]
    tree_scores = []

    for depth in depths:
        tree = RegressionTree(max_depth=depth, min_samples_split=200, min_samples_leaf=100)
        tree.fit(X_train, y_train)
        pred_tree = tree.predict(X_val)
        score = rmse(y_val, pred_tree)
        tree_scores.append(score)
        print(f"depth = {depth}, RMSE = {score:.2f}")

    best_tree_rmse = min(tree_scores)

    print("\n--- Random Forest Sweep ---")
    tree_counts = [10, 20, 50]
    rf_scores = []

    for n_trees in tree_counts:
        rf = RandomForestRegressorSimple(
            n_trees=n_trees,
            max_depth=5,
            min_samples_split=200,
            min_samples_leaf=100,
            sample_frac=0.5,
            seed=0
        )
        rf.fit(X_train, y_train)
        pred_rf = rf.predict(X_val)
        score = rmse(y_val, pred_rf)
        rf_scores.append(score)
        print(f"n_trees = {n_trees}, RMSE = {score:.2f}")

    best_rf_rmse = min(rf_scores)

    print("\n--- Summary ---")
    print("Best baseline RMSE:", min(rmse_base1, rmse_base2))
    print("Linear Regression RMSE:", rmse_lin)
    print("Best kNN RMSE:", best_knn_rmse, "(subsample)")
    print("Best Tree RMSE:", best_tree_rmse)
    print("Best Random Forest RMSE:", best_rf_rmse)

    # ========================================================
    # 11. Easy graphs
    # ========================================================

    print("\nSaving graphs in ./plots/ ...")

    # Graph 1: overall model comparison
    model_names = [
        "Baseline\nStore-Dept",
        "Baseline\nStore-Dept-Week",
        "Linear\nRegression",
        "Best\nkNN",
        "Best\nTree",
        "Best\nRandom Forest"
    ]
    model_scores = [
        rmse_base1,
        rmse_base2,
        rmse_lin,
        best_knn_rmse,
        best_tree_rmse,
        best_rf_rmse
    ]

    plt.figure(figsize=(10, 6))
    plt.bar(model_names, model_scores)
    plt.ylabel("RMSE")
    plt.title("Model Comparison on Walmart Sales")
    save_plot("model_comparison_rmse.png")

    # Graph 2: kNN sweep
    plt.figure(figsize=(8, 5))
    plt.plot(ks, knn_scores, marker="o")
    plt.xlabel("k")
    plt.ylabel("RMSE")
    plt.title("kNN Performance vs k")
    save_plot("knn_sweep.png")

    # Graph 3: Decision tree depth sweep
    plt.figure(figsize=(8, 5))
    plt.plot(depths, tree_scores, marker="o")
    plt.xlabel("Tree Depth")
    plt.ylabel("RMSE")
    plt.title("Decision Tree Performance vs Depth")
    save_plot("tree_depth_sweep.png")

    # Graph 4: Random forest sweep
    plt.figure(figsize=(8, 5))
    plt.plot(tree_counts, rf_scores, marker="o")
    plt.xlabel("Number of Trees")
    plt.ylabel("RMSE")
    plt.title("Random Forest Performance vs Number of Trees")
    save_plot("random_forest_sweep.png")

    print("Saved:")
    print("- plots/model_comparison_rmse.png")
    print("- plots/knn_sweep.png")
    print("- plots/tree_depth_sweep.png")
    print("- plots/random_forest_sweep.png")


if __name__ == "__main__":
    run()