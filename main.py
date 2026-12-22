import argparse
from itertools import count
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from matplotlib.patches import Circle
from mlxtend.frequent_patterns import association_rules, fpgrowth
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    r2_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, label_binarize
from synthetic import COLUMNS, generate

OUT = Path("outputs")
FIGURES = count(1)
plt.switch_backend("Agg")
plt.rcParams["figure.figsize"] = (11, 7)


def save_plot():
    plt.savefig(OUT / f"figure-{next(FIGURES):02}.png", dpi=120, bbox_inches="tight")
    plt.close()


def validate(df):
    if len(df) < 5000 or not np.isfinite(df[COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Supply at least 5000 complete, finite numeric rows.")
    if df["user_engagement_score"].nunique() < 3:
        raise ValueError("The target must vary.")


def execute_phase_1(input_path, output_path):
    """Reduce numeric storage and cache only the analysis columns."""
    df = pd.read_csv(input_path, usecols=COLUMNS)
    validate(df)
    initial_memory = df.memory_usage(deep=True).sum() / 1024**2
    for col in df.columns:
        col_type = df[col].dtype
        if col_type != "object" and (not pd.api.types.is_datetime64_any_dtype(df[col])):
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type).startswith("int"):
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            elif str(col_type).startswith("float"):
                if (
                    c_min > np.finfo(np.float32).min
                    and c_max < np.finfo(np.float32).max
                ):
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    final_memory = df.memory_usage(deep=True).sum() / 1024**2

    df.to_csv(output_path, compression="gzip", index=False)
    print(f"Frame memory (MiB): {initial_memory:.2f} to {final_memory:.2f}")


def execute_phase_2(file_path):
    """Standardize five behaviors, cluster them and project into two dimensions."""
    target_features = [
        "daily_active_minutes_instagram",
        "posts_created_per_week",
        "reels_watched_per_day",
        "dms_sent_per_week",
        "ads_clicked_per_day",
    ]
    df = pd.read_csv(
        file_path, usecols=target_features, compression="gzip", dtype="float32"
    )
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    kmeans = MiniBatchKMeans(
        n_clusters=5, batch_size=8192, random_state=42, n_init=3, max_iter=100
    )
    labels = kmeans.fit_predict(X_scaled)
    df_temp = df.copy()
    df_temp["Cluster"] = labels
    cluster_means = df_temp.groupby("Cluster").mean()
    persona_mapping = {}
    assigned_clusters = set()
    inactive_cluster = cluster_means["daily_active_minutes_instagram"].idxmin()
    persona_mapping[inactive_cluster] = "Low-Activity"
    assigned_clusters.add(inactive_cluster)
    remaining_clusters = [c for c in range(5) if c not in assigned_clusters]
    candidates = [
        ("posts_created_per_week", "Content Creators"),
        ("reels_watched_per_day", "Passive Consumers"),
        ("dms_sent_per_week", "Social & Messenger"),
        ("ads_clicked_per_day", "Ad-Responsive"),
    ]
    for feature, persona_name in candidates:
        best_cluster = cluster_means.loc[list(remaining_clusters), feature].idxmax()
        persona_mapping[best_cluster] = persona_name
        remaining_clusters.remove(best_cluster)
    for cid, name in persona_mapping.items():
        print(f"  Cluster {cid} -> {name.replace('\n', ' ')}")
    df_visual = df.copy()
    df_visual["Persona"] = [persona_mapping[label] for label in labels]
    plt.figure(figsize=(10, 6))
    counts = df_visual["Persona"].value_counts(normalize=True) * 100
    sns.barplot(
        x=counts.values, y=counts.index, hue=counts.index, palette="muted", legend=False
    )
    plt.title(
        "Percentage Distribution of Behavioral Personas",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Percentage (%)")
    plt.ylabel("Persona")
    plt.tight_layout()
    save_plot()
    plt.figure(figsize=(11, 7))
    grouped_scaled = pd.DataFrame(X_scaled, columns=target_features)
    grouped_scaled["Persona"] = [persona_mapping[label] for label in labels]
    heatmap_data = grouped_scaled.groupby("Persona").mean()
    sns.heatmap(heatmap_data, annot=True, cmap="YlGnBu", fmt=".2f", linewidths=0.5)
    plt.title(
        "Persona Feature Profiles (Z-Score)",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    plt.xlabel("Behavioral Feature")
    plt.ylabel("Persona")
    plt.xticks(rotation=15)
    plt.tight_layout()
    save_plot()
    np.random.seed(42)
    sample_indices = np.random.choice(X_scaled.shape[0], 1000, replace=False)
    X_sample = X_scaled[sample_indices]
    labels_sample = labels[sample_indices]
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_sample)
    scaler_mxs = MinMaxScaler(feature_range=(0.05, 0.95))
    X_projected = scaler_mxs.fit_transform(X_pca)
    _fig, ax = plt.subplots(figsize=(10, 9))
    base_colors = sns.color_palette("Set1", 5)
    for cluster_id in np.unique(labels_sample):
        cluster_points = X_projected[labels_sample == cluster_id]
        centroid = np.mean(cluster_points, axis=0)
        color = base_colors[cluster_id]
        std_dev = np.std(cluster_points)
        radii = [std_dev * 1.0, std_dev * 2.0, std_dev * 3.5]
        alphas = [0.12, 0.06, 0.02]
        for r, alpha in zip(radii, alphas):
            halo = Circle(centroid, r, color=color, alpha=alpha, lw=0, zorder=1)
            ax.add_patch(halo)
        ax.scatter(
            centroid[0],
            centroid[1],
            color="black",
            marker="+",
            s=100,
            zorder=4,
            alpha=0.8,
        )
        clean_label = persona_mapping[cluster_id].split("\n")[0]
        ax.scatter(
            cluster_points[:, 0],
            cluster_points[:, 1],
            color=color,
            label=clean_label,
            alpha=0.85,
            s=25,
            zorder=3,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", linewidth=0.5, color="#d3d3d3")
    plt.title(
        "Visual Topology of Clustered Users (PCA)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Dimension 1 (Normalized)")
    plt.ylabel("Dimension 2 (Normalized)")
    plt.legend(title="Persona", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    save_plot()


def execute_phase_3(file_path):
    """Estimate variance inflation and score the linear baseline."""
    features = [
        "daily_active_minutes_instagram",
        "sessions_per_day",
        "posts_created_per_week",
        "reels_watched_per_day",
        "stories_viewed_per_day",
        "likes_given_per_day",
        "comments_written_per_day",
        "dms_sent_per_week",
        "ads_clicked_per_day",
        "age",
        "sleep_hours_per_night",
        "exercise_hours_per_week",
    ]
    target = "user_engagement_score"
    df = pd.read_csv(
        file_path, usecols=features + [target], compression="gzip", dtype="float32"
    )
    X = df[features]
    y = df[target]
    X_sample = X.sample(min(len(X), 50000), random_state=42)
    vif_data = []
    for feature in X_sample.columns:
        y_vif = X_sample[feature]
        X_vif = X_sample.drop(columns=[feature])
        lr_vif = LinearRegression()
        lr_vif.fit(X_vif, y_vif)
        r2 = lr_vif.score(X_vif, y_vif)
        vif = 1.0 / (1.0 - r2) if r2 < 1.0 else float("inf")
        vif_data.append(vif)
    vif_df = pd.DataFrame({"Feature": X_sample.columns, "VIF": vif_data}).sort_values(
        by="VIF", ascending=False
    )
    print(vif_df.to_string(index=False))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
    print(f"  R2 Score: {r2_score(y_test, y_pred):.4f}")
    coef_df = pd.DataFrame(
        {"Feature": features, "Coefficient": model.coef_}
    ).sort_values(by="Coefficient", ascending=False)
    plt.figure(figsize=(12, 7))
    colors = ["#2b5c8f" if val >= 0 else "#c0392b" for val in coef_df["Coefficient"]]
    sns.barplot(
        x="Coefficient",
        y="Feature",
        data=coef_df,
        palette=colors,
        hue="Feature",
        legend=False,
    )
    plt.axvline(x=0, color="black", linestyle="--", linewidth=1)
    plt.title(
        "Standardized Coefficients: Linear associations with User Engagement",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Coefficient Value")
    plt.ylabel("Feature Name")
    plt.tight_layout()
    save_plot()
    np.random.seed(42)
    sample_indices = np.random.choice(len(y_test), 1000, replace=False)
    y_test_sample = y_test.iloc[sample_indices]
    y_pred_sample = y_pred[sample_indices]
    plt.figure(figsize=(10, 8))
    plt.scatter(
        y_test_sample,
        y_pred_sample,
        color="#2980b9",
        alpha=0.6,
        edgecolors="none",
        s=30,
    )
    min_val = min(y_test_sample.min(), y_pred_sample.min())
    max_val = max(y_test_sample.max(), y_pred_sample.max())
    plt.plot(
        [min_val, max_val],
        [min_val, max_val],
        color="#e74c3c",
        linestyle="--",
        linewidth=2,
        label="Ideal Fit",
    )
    plt.title(
        "Actual vs Predicted User Engagement Score (Linear Model)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.legend()
    plt.tight_layout()
    save_plot()
    residuals_sample = y_test_sample - y_pred_sample
    plt.figure(figsize=(10, 8))
    plt.scatter(
        y_pred_sample,
        residuals_sample,
        color="#8e44ad",
        alpha=0.6,
        edgecolors="none",
        s=30,
    )
    plt.axhline(y=0, color="#e74c3c", linestyle="--", linewidth=2)
    plt.title(
        "Residuals vs Fitted Values (Linear Model Diagnostics)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Predicted Value")
    plt.ylabel("Residuals")
    plt.tight_layout()
    save_plot()


def execute_phase_4(file_path):
    """Fit boosted regression trees and plot their measured importances."""
    target_cols = [
        "daily_active_minutes_instagram",
        "posts_created_per_week",
        "reels_watched_per_day",
        "stories_viewed_per_day",
        "likes_given_per_day",
        "comments_written_per_day",
        "dms_sent_per_week",
        "ads_clicked_per_day",
        "age",
        "sessions_per_day",
        "exercise_hours_per_week",
        "sleep_hours_per_night",
        "user_engagement_score",
    ]
    df = pd.read_csv(
        file_path, usecols=target_cols, compression="gzip", dtype=np.float32
    )
    X = df.drop(columns=["user_engagement_score"])
    y = df["user_engagement_score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("Training XGBoost with histogram splits.")
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        tree_method="hist",
        random_state=42,
        n_jobs=3,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
    print(f"  R2 Score: {r2_score(y_test, y_pred):.4f}")
    plt.figure(figsize=(10, 6))
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    sns.barplot(
        x=importances[indices],
        y=X_test.columns[indices],
        hue=X_test.columns[indices],
        palette="viridis",
        legend=False,
    )
    plt.title(
        "Feature Importance: Predictors of User Engagement Score (Non-Linear)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Relative Importance Value")
    plt.ylabel("Feature Name")
    plt.tight_layout()
    save_plot()
    np.random.seed(42)
    sample_indices = np.random.choice(len(y_test), size=1000, replace=False)
    y_test_sample = y_test.iloc[sample_indices].values
    y_pred_sample = y_pred[sample_indices]
    plt.figure(figsize=(8, 7))
    plt.scatter(
        y_test_sample, y_pred_sample, alpha=0.5, color="teal", edgecolors="none", s=20
    )
    plt.plot(
        [y_test_sample.min(), y_test_sample.max()],
        [y_test_sample.min(), y_test_sample.max()],
        color="red",
        linestyle="--",
    )
    plt.title(
        "Actual vs Predicted User Engagement Score (XGBoost Regressor)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.tight_layout()
    save_plot()


def execute_phase_5(file_path):
    """Compare two classifiers on at most 300,000 observations."""
    cols = [
        "daily_active_minutes_instagram",
        "posts_created_per_week",
        "reels_watched_per_day",
        "likes_given_per_day",
        "dms_sent_per_week",
        "user_engagement_score",
    ]
    df = pd.read_csv(file_path, usecols=cols, compression="gzip")
    df = df.sample(n=min(len(df), 300000), random_state=42).reset_index(drop=True)
    train_ids, test_ids = train_test_split(df.index, test_size=0.2, random_state=42)
    quantiles = df.loc[train_ids, "user_engagement_score"].quantile([0.33, 0.66])
    df["target"] = pd.cut(
        df["user_engagement_score"],
        bins=[-np.inf, quantiles[0.33], quantiles[0.66], np.inf],
        labels=[0, 1, 2],
    )
    X = df.drop(columns=["user_engagement_score", "target"])
    y = df["target"].astype(int)
    X_train, X_test, y_train, y_test = (
        X.loc[train_ids],
        X.loc[test_ids],
        y.loc[train_ids],
        y.loc[test_ids],
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    rf = RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced", n_jobs=3
    )
    rf.fit(X_train_scaled, y_train)
    rf_preds = rf.predict(X_test_scaled)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        tree_method="hist",
        random_state=42,
        n_jobs=3,
    )
    xgb_clf.fit(X_train_scaled, y_train)
    xgb_preds = xgb_clf.predict(X_test_scaled)
    print("Random forest")
    print(
        classification_report(y_test, rf_preds, target_names=["Low", "Medium", "High"])
    )
    print("XGBoost")
    print(
        classification_report(y_test, xgb_preds, target_names=["Low", "Medium", "High"])
    )
    rf_acc = accuracy_score(y_test, rf_preds)
    xgb_acc = accuracy_score(y_test, xgb_preds)
    rf_f1 = f1_score(y_test, rf_preds, average="macro")
    xgb_f1 = f1_score(y_test, xgb_preds, average="macro")
    metrics_df = pd.DataFrame(
        {
            "Model": ["Random Forest", "Random Forest", "XGBoost", "XGBoost"],
            "Metric": [
                "Overall Accuracy",
                "Macro F1-Score",
                "Overall Accuracy",
                "Macro F1-Score",
            ],
            "Value": [rf_acc, rf_f1, xgb_acc, xgb_f1],
        }
    )
    plt.figure(figsize=(8, 6))
    ax = sns.barplot(
        x="Metric", y="Value", hue="Model", data=metrics_df, palette="Set2"
    )
    plt.title(
        "Overall Metrics: XGBoost vs Random Forest Classifier",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.ylabel("Score")
    plt.ylim(0.0, 1.05)
    for p in ax.patches:
        ax.annotate(
            f"{p.get_height():.3f}",
            (p.get_x() + p.get_width() / 2.0, p.get_height() + 0.01),
            ha="center",
        )
    plt.tight_layout()
    save_plot()
    cm_rf = confusion_matrix(y_test, rf_preds)
    cm_xgb = confusion_matrix(y_test, xgb_preds)
    _fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(
        cm_rf,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=axes[0],
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
    )
    axes[0].set_title("Confusion Matrix: Random Forest")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    sns.heatmap(
        cm_xgb,
        annot=True,
        fmt="d",
        cmap="Purples",
        ax=axes[1],
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
    )
    axes[1].set_title("Confusion Matrix: XGBoost")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    plt.tight_layout()
    save_plot()


def execute_phase_6(file_path):
    """Evaluate boosted classification on the full input split."""
    cols = [
        "daily_active_minutes_instagram",
        "posts_created_per_week",
        "reels_watched_per_day",
        "likes_given_per_day",
        "dms_sent_per_week",
        "user_engagement_score",
    ]
    df = pd.read_csv(file_path, usecols=cols, compression="gzip")
    train_ids, test_ids = train_test_split(df.index, test_size=0.2, random_state=42)
    quantiles = df.loc[train_ids, "user_engagement_score"].quantile([0.33, 0.66])
    df["target"] = pd.cut(
        df["user_engagement_score"],
        bins=[-np.inf, quantiles[0.33], quantiles[0.66], np.inf],
        labels=[0, 1, 2],
    )
    X = df.drop(columns=["user_engagement_score", "target"])
    y = df["target"].astype(int)
    X_train, X_test, y_train, y_test = (
        X.loc[train_ids],
        X.loc[test_ids],
        y.loc[train_ids],
        y.loc[test_ids],
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    champion_xgb = xgb.XGBClassifier(
        n_estimators=150,
        learning_rate=0.08,
        max_depth=6,
        tree_method="hist",
        random_state=42,
        n_jobs=3,
    )
    champion_xgb.fit(X_train_scaled, y_train)
    preds = champion_xgb.predict(X_test_scaled)
    probs = champion_xgb.predict_proba(X_test_scaled)
    print(classification_report(y_test, preds, target_names=["Low", "Medium", "High"]))
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
    )
    plt.title(
        "Confusion Matrix: XGBoost (Full input split)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()
    save_plot()
    plt.figure(figsize=(10, 6))
    importances = champion_xgb.feature_importances_
    indices = np.argsort(importances)[::-1]
    sns.barplot(
        x=importances[indices],
        y=X.columns[indices],
        hue=X.columns[indices],
        palette="plasma",
        legend=False,
    )
    plt.title(
        "XGBoost Feature Importance: Engagement predictors",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Relative Importance Value")
    plt.ylabel("Feature Name")
    plt.tight_layout()
    save_plot()
    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    fpr = {}
    tpr = {}
    roc_auc = {}
    for i in range(3):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    class_names = ["Low", "Medium", "High"]
    colors = ["#e74c3c", "#f39c12", "#2ecc71"]
    plt.figure(figsize=(9, 7))
    for i, color in zip(range(3), colors):
        plt.plot(
            fpr[i],
            tpr[i],
            color=color,
            lw=2,
            label=f"ROC curve of class {class_names[i]} (AUC = {roc_auc[i]:.3f})",
        )
    plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title(
        "Receiver Operating Characteristic (ROC) - XGBoost Multiclass",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.legend(loc="lower right")
    plt.tight_layout()
    save_plot()


def execute_phase_7(file_path):
    """Mine upper-quartile co-occurrences with FP-Growth."""
    cols = [
        "daily_active_minutes_instagram",
        "posts_created_per_week",
        "reels_watched_per_day",
        "likes_given_per_day",
        "dms_sent_per_week",
        "ads_clicked_per_day",
    ]
    df = pd.read_csv(file_path, usecols=cols, compression="gzip")
    df = df.sample(n=min(len(df), 200000), random_state=42).reset_index(drop=True)
    basket = pd.DataFrame()
    q_active_time = df["daily_active_minutes_instagram"].quantile(0.75)
    q_posts = df["posts_created_per_week"].quantile(0.75)
    q_reels = df["reels_watched_per_day"].quantile(0.75)
    q_likes = df["likes_given_per_day"].quantile(0.75)
    q_dms = df["dms_sent_per_week"].quantile(0.75)
    q_ads = df["ads_clicked_per_day"].quantile(0.75)
    basket["High_Active_Time"] = df["daily_active_minutes_instagram"] >= q_active_time
    basket["Content_Creator"] = df["posts_created_per_week"] >= q_posts
    basket["Heavy_Reels_Viewer"] = df["reels_watched_per_day"] >= q_reels
    basket["Frequent_Liker"] = df["likes_given_per_day"] >= q_likes
    basket["Active_Chatter"] = df["dms_sent_per_week"] >= q_dms
    basket["Ad_Responder"] = df["ads_clicked_per_day"] >= q_ads
    frequent_itemsets = fpgrowth(basket, min_support=0.05, use_colnames=True)
    rules = association_rules(
        frequent_itemsets, num_itemsets=len(df), metric="lift", min_threshold=1.2
    )
    if rules.empty:
        print("No rules met both thresholds.")
        return
    rules = rules.sort_values(by="lift", ascending=False).reset_index(drop=True)
    rules["antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consequents"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    print(
        rules[["antecedents", "consequents", "support", "confidence", "lift"]]
        .head(10)
        .to_string(index=False)
    )
    plt.figure(figsize=(9, 7))
    scatter = plt.scatter(
        rules["support"],
        rules["confidence"],
        c=rules["lift"],
        cmap="viridis",
        s=rules["lift"] * 150,
        alpha=0.8,
    )
    plt.colorbar(scatter, label="Lift Score (Strength of Rule)")
    plt.title(
        "Rules Diagnostic: Support vs Confidence Colored by Lift",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Support")
    plt.ylabel("Confidence")
    plt.tight_layout()
    save_plot()
    plt.figure(figsize=(9, 5))
    sns.histplot(rules["lift"], bins=15, kde=True, color="purple")
    plt.axvline(x=1.0, color="red", linestyle="--")
    plt.title(
        "Distribution of Lift Values Across Rules",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Lift Value")
    plt.ylabel("Frequency (Count of Rules)")
    plt.tight_layout()
    save_plot()


def main():
    parser = argparse.ArgumentParser(
        description="Analyze engagement signals or run a synthetic demonstration."
    )
    parser.add_argument(
        "--input", type=Path, help="CSV with the fields listed in synthetic.py"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    source = args.input
    if source is None:
        source = OUT / "demo.csv"
        generate().to_csv(source, index=False)
        print("Synthetic example | 6000 rows")
    cache = OUT / "clean.csv.gz"
    if source.resolve() == cache.resolve():
        raise ValueError("Use a separate input file.")
    execute_phase_1(source, cache)
    for phase in [
        execute_phase_2,
        execute_phase_3,
        execute_phase_4,
        execute_phase_5,
        execute_phase_6,
        execute_phase_7,
    ]:
        print(phase.__doc__)
        phase(cache)


if __name__ == "__main__":
    main()
