import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ---------------- LOAD DATA ----------------
data = pd.read_csv("dataset.csv")
data["DateTime"] = pd.to_datetime(data["DateTime"])

# ---------------- LOCATION MAPPING ----------------
junction_names = {
    1: "Blue Area",
    2: "Faizabad Interchange",
    3: "Zero Point",
    4: "Islamabad Expressway",
    5: "Peshawar Mor",
    6: "Kashmir Highway"
}

# ---------------- FEATURE ENGINEERING ----------------
data["Time"] = data["DateTime"].dt.hour
data["Weekday_Number"] = data["DateTime"].dt.weekday
data["Day"] = data["Weekday_Number"].apply(lambda x: 1 if x >= 5 else 0)  # 0=Weekday, 1=Weekend
data["Location_Name"] = data["Junction"].map(junction_names)

# ---------------- TARGET CREATION ----------------
low_threshold = data["Vehicles"].quantile(0.33)
high_threshold = data["Vehicles"].quantile(0.66)

def traffic_level(v):
    if v <= low_threshold:
        return 0
    elif v <= high_threshold:
        return 1
    else:
        return 2

data["Traffic"] = data["Vehicles"].apply(traffic_level)

# ---------------- FEATURES / TARGET ----------------
X = data[["Time", "Day", "Junction"]]
y = data["Traffic"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------- MODELS ----------------
models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = []

best_model_name = None
best_model = None
best_accuracy = 0

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": round(acc * 100, 2),
        "Precision": round(prec * 100, 2),
        "Recall": round(rec * 100, 2),
        "F1-Score": round(f1 * 100, 2)
    })

    print(f"\n{'='*70}")
    print(f"MODEL: {name}")
    print(f"{'='*70}")
    print(f"Accuracy : {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall   : {rec*100:.2f}%")
    print(f"F1-Score : {f1*100:.2f}%")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Low", "Medium", "High"],
        zero_division=0
    ))

    if acc > best_accuracy:
        best_accuracy = acc
        best_model_name = name
        best_model = model

# ---------------- RESULTS TABLE ----------------
results_df = pd.DataFrame(results)
print("\nFinal Comparison Table:")
print(results_df)

# Save comparison table
results_df.to_csv("model_metrics.csv", index=False)

# ---------------- FIGURE 1: MODEL COMPARISON ----------------
plt.figure(figsize=(8, 5))
x = np.arange(len(results_df["Model"]))
width = 0.18

plt.bar(x - 1.5*width, results_df["Accuracy"], width, label="Accuracy")
plt.bar(x - 0.5*width, results_df["Precision"], width, label="Precision")
plt.bar(x + 0.5*width, results_df["Recall"], width, label="Recall")
plt.bar(x + 1.5*width, results_df["F1-Score"], width, label="F1-Score")

plt.xticks(x, results_df["Model"])
plt.ylabel("Score (%)")
plt.title("Performance Comparison of Machine Learning Models")
plt.legend()
plt.tight_layout()
plt.savefig("figure_model_comparison.png", dpi=300)
plt.show()

# ---------------- CONFUSION MATRIX FOR BEST MODEL ----------------
y_best_pred = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_best_pred)

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Low", "Medium", "High"]
)
disp.plot(ax=ax, colorbar=False)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.tight_layout()
plt.savefig("figure_confusion_matrix.png", dpi=300)
plt.show()

# ---------------- FIGURE 3: HOURLY TRAFFIC TREND ----------------
hourly_avg = data.groupby("Time")["Vehicles"].mean()

plt.figure(figsize=(8, 5))
plt.plot(hourly_avg.index, hourly_avg.values, marker='o')
plt.xlabel("Hour of Day")
plt.ylabel("Average Vehicle Count")
plt.title("Average Traffic Volume by Hour")
plt.xticks(range(0, 24))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("figure_hourly_trend.png", dpi=300)
plt.show()

# ---------------- OPTIONAL FIGURE 4: LOCATION-WISE AVERAGE ----------------
location_avg = data.groupby("Location_Name")["Vehicles"].mean().sort_values(ascending=False)

plt.figure(figsize=(9, 5))
plt.bar(location_avg.index, location_avg.values)
plt.xlabel("Location")
plt.ylabel("Average Vehicle Count")
plt.title("Average Traffic Volume by Location")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("figure_location_average.png", dpi=300)
plt.show()

print("\nBest Model:", best_model_name)
print("All outputs saved successfully:")
print("- model_metrics.csv")
print("- figure_model_comparison.png")
print("- figure_confusion_matrix.png")
print("- figure_hourly_trend.png")
print("- figure_location_average.png")