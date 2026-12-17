import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Islamabad Smart Traffic Prediction System",
    page_icon="🚗",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.title-text {
    font-size: 40px;
    font-weight: 800;
    color: #1f2937;
    margin-bottom: 8px;
}
.sub-text {
    font-size: 18px;
    color: #4b5563;
    margin-bottom: 12px;
}
.card {
    background-color: white;
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.08);
    margin-bottom: 18px;
}
.small-label {
    font-size: 14px;
    color: #6b7280;
    margin-bottom: 4px;
}
.big-value {
    font-size: 24px;
    font-weight: 700;
    color: #111827;
}
.footer-note {
    color: #6b7280;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- ISLAMABAD JUNCTION MAPPING ----------------
junction_names = {
    1: "Blue Area",
    2: "Faizabad Interchange",
    3: "Zero Point",
    4: "Islamabad Expressway",
    5: "Peshawar Mor",
    6: "Kashmir Highway"
}

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("dataset.csv")
    df['DateTime'] = pd.to_datetime(df['DateTime'])

    # Feature engineering
    df['Time'] = df['DateTime'].dt.hour
    df['Weekday_Number'] = df['DateTime'].dt.weekday
    df['Day'] = df['Weekday_Number'].apply(lambda x: 1 if x >= 5 else 0)  # 0=Weekday, 1=Weekend

    # Add location labels from Islamabad mapping
    df['Location_Name'] = df['Junction'].map(junction_names)

    # Convert Vehicles into traffic classes using quantiles
    low_threshold = df['Vehicles'].quantile(0.33)
    high_threshold = df['Vehicles'].quantile(0.66)

    def traffic_level(v):
        if v <= low_threshold:
            return 0
        elif v <= high_threshold:
            return 1
        else:
            return 2

    df['Traffic'] = df['Vehicles'].apply(traffic_level)

    return df, low_threshold, high_threshold

data, low_threshold, high_threshold = load_data()

# ---------------- MODEL TRAINING ----------------
@st.cache_resource
def train_models(df):
    X = df[['Time', 'Day', 'Junction']]
    y = df['Traffic']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    knn = KNeighborsClassifier(n_neighbors=5)
    dt = DecisionTreeClassifier(random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)

    knn.fit(X_train, y_train)
    dt.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    knn_acc = accuracy_score(y_test, knn.predict(X_test))
    dt_acc = accuracy_score(y_test, dt.predict(X_test))
    rf_acc = accuracy_score(y_test, rf.predict(X_test))

    return knn, dt, rf, knn_acc, dt_acc, rf_acc

knn_model, dt_model, rf_model, knn_acc, dt_acc, rf_acc = train_models(data)

model_accuracies = {
    "KNN": knn_acc,
    "Decision Tree": dt_acc,
    "Random Forest": rf_acc
}
best_model_name = max(model_accuracies, key=model_accuracies.get)

if best_model_name == "KNN":
    best_model = knn_model
elif best_model_name == "Decision Tree":
    best_model = dt_model
else:
    best_model = rf_model

# ---------------- HEADER ----------------
st.markdown(
    '<div class="title-text">🚗 Islamabad Smart Traffic Congestion Prediction System</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="sub-text">Predict expected traffic levels using time, day type, and major Islamabad traffic points.</div>',
    unsafe_allow_html=True
)
st.markdown(
    "This system uses machine learning to predict congestion and support smarter travel decisions using an Islamabad-oriented demonstration dataset."
)

# ---------------- SIDEBAR ----------------
st.sidebar.header("Project Information")
st.sidebar.write("**Project Type:** AIML Traffic Prediction")
st.sidebar.write("**City Context:** Islamabad, Pakistan")
st.sidebar.write("**Features Used:** Time, Day, Location")
st.sidebar.write("**Target:** Traffic Level (Low / Medium / High)")
st.sidebar.write("**Best Model Selected Automatically:** " + best_model_name)

st.sidebar.markdown("---")
st.sidebar.markdown("### System Type")
st.sidebar.success("Decision Support System (DSS)")

st.sidebar.markdown("---")
st.sidebar.write("**Traffic Label Rules (from vehicle count):**")
st.sidebar.write(f"- Low: Vehicles ≤ {int(low_threshold)}")
st.sidebar.write(f"- Medium: Vehicles > {int(low_threshold)} and ≤ {int(high_threshold)}")
st.sidebar.write(f"- High: Vehicles > {int(high_threshold)}")

st.sidebar.markdown("---")
st.sidebar.write("**Islamabad Locations Used:**")
for key, value in junction_names.items():
    st.sidebar.write(f"{key} → {value}")

# ---------------- INPUT + SUMMARY ----------------
left_col, right_col = st.columns([1, 1])

with left_col:
    st.subheader("📥 Enter Input Conditions")

    time = st.slider("Select Time (Hour)", 0, 23, 9)

    day_input = st.selectbox("Select Day Type", ["Weekday", "Weekend"])
    day = 0 if day_input == "Weekday" else 1

    selected_location = st.selectbox("Select Location", list(junction_names.values()))

    # Convert selected location name back to junction number
    junction = [k for k, v in junction_names.items() if v == selected_location][0]

    predict_button = st.button("Predict Traffic", use_container_width=True)

with right_col:
    st.subheader("📌 Input Summary")
    st.markdown(f"""
    <div class="card">
        <div class="small-label">Selected Time</div>
        <div class="big-value">{time}:00</div>
        <br>
        <div class="small-label">Selected Day Type</div>
        <div class="big-value">{day_input}</div>
        <br>
        <div class="small-label">Selected Location</div>
        <div class="big-value">{selected_location}</div>
        <br>
        <div class="small-label">Prediction Model</div>
        <div class="big-value">{best_model_name}</div>
    </div>
    """, unsafe_allow_html=True)

# ---------------- PREDICTION SECTION ----------------
if predict_button:
    input_data = pd.DataFrame([[time, day, junction]], columns=['Time', 'Day', 'Junction'])

    result = best_model.predict(input_data)[0]
    probabilities = best_model.predict_proba(input_data)[0]
    confidence = round(max(probabilities) * 100, 2)

    traffic_map = {
        0: "Low Traffic ✅",
        1: "Medium Traffic ⚠️",
        2: "High Traffic 🚗🚗🚗"
    }

    suggestion_map = {
        0: "Traffic conditions are favorable. This is a good time to travel.",
        1: "Moderate congestion is expected. You may face some delay.",
        2: "Heavy congestion is expected. Consider delaying travel or choosing another route."
    }

    st.subheader("🔍 Prediction Result")

    st.markdown(f"""
    <div class="card">
        <div class="small-label">Predicted Traffic Condition</div>
        <div class="big-value">{traffic_map[result]}</div>
        <br>
        <div class="small-label">Prediction Confidence</div>
        <div class="big-value">{confidence}%</div>
        <br>
        <div class="small-label">Selected Islamabad Location</div>
        <div class="big-value">{selected_location}</div>
        <br>
        <div class="small-label">Smart Travel Suggestion</div>
        <div style="font-size:18px; color:#374151; font-weight:500;">{suggestion_map[result]}</div>
    </div>
    """, unsafe_allow_html=True)

    if result == 0:
        st.success(suggestion_map[result])
    elif result == 1:
        st.warning(suggestion_map[result])
    else:
        st.error(suggestion_map[result])

# ---------------- MODEL COMPARISON ----------------
st.markdown("---")
st.subheader("📊 Model Comparison")

m1, m2, m3 = st.columns(3)

with m1:
    st.metric("KNN Accuracy", f"{knn_acc * 100:.2f}%")

with m2:
    st.metric("Decision Tree Accuracy", f"{dt_acc * 100:.2f}%")

with m3:
    st.metric("Random Forest Accuracy", f"{rf_acc * 100:.2f}%")

# ---------------- TRAFFIC ANALYTICS DASHBOARD ----------------
st.markdown("---")
st.subheader("📈 Traffic Analytics Dashboard")

c1, c2 = st.columns(2)

with c1:
    st.markdown("### Traffic Distribution")
    traffic_counts = data['Traffic'].value_counts().sort_index()
    labels = ['Low', 'Medium', 'High']

    fig1, ax1 = plt.subplots(figsize=(6, 4))
    bars = ax1.bar(labels, traffic_counts.values)

    ax1.set_xlabel("Traffic Level")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Traffic Class Distribution")

    for bar in bars:
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(traffic_counts.values) * 0.01,
            f"{int(height)}",
            ha='center',
            va='bottom'
        )

    st.pyplot(fig1)

with c2:
    st.markdown("### Peak Traffic Hours")
    peak_data = data[data['Traffic'] == 2]['Time'].value_counts().sort_index()

    if not peak_data.empty:
        top_peak_hours = data[data['Traffic'] == 2]['Time'].value_counts().nlargest(5).index.tolist()
        peak_display = ", ".join([f"{int(h)}:00" for h in sorted(top_peak_hours)])
        st.info(f"Peak traffic most commonly occurs at: {peak_display}")

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.plot(peak_data.index, peak_data.values, marker='o')
        ax2.set_xlabel("Hour of Day")
        ax2.set_ylabel("High Traffic Frequency")
        ax2.set_title("Peak Hour Trend")
        ax2.set_xticks(sorted(peak_data.index))
        st.pyplot(fig2)
    else:
        st.info("No peak traffic hours found.")

# ---------------- BEST TIME TO TRAVEL ----------------
st.markdown("---")
st.subheader("🟢 Best Time to Travel")

low_traffic_counts = data[data['Traffic'] == 0]['Time'].value_counts()

if not low_traffic_counts.empty:
    best_hours = low_traffic_counts.nlargest(5).index.tolist()
    best_hours_display = ", ".join([f"{int(h)}:00" for h in sorted(best_hours)])
    st.success(f"Recommended low-traffic hours: {best_hours_display}")
else:
    st.info("No recommended low-traffic hours found.")

# ---------------- LOCATION-WISE ANALYSIS ----------------
st.markdown("---")
st.subheader("🛣 Islamabad Location-wise Average Vehicles")

location_avg = data.groupby('Location_Name')['Vehicles'].mean().sort_values(ascending=False)

fig3, ax3 = plt.subplots(figsize=(10, 4))
bars = ax3.bar(location_avg.index, location_avg.values)
ax3.set_xlabel("Location")
ax3.set_ylabel("Average Vehicle Count")
ax3.set_title("Average Traffic by Islamabad Location")
ax3.tick_params(axis='x', rotation=20)

for bar in bars:
    height = bar.get_height()
    ax3.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.5,
        f"{height:.1f}",
        ha='center',
        va='bottom'
    )

st.pyplot(fig3)

# ---------------- SMART LOCATION INSIGHT ----------------
st.subheader("📍 Smart Location Insight")

highest_location = data.groupby('Location_Name')['Vehicles'].mean().idxmax()
lowest_location = data.groupby('Location_Name')['Vehicles'].mean().idxmin()

st.warning(f"Most congested location on average: {highest_location}")
st.success(f"Least congested location on average: {lowest_location}")

# ---------------- DATA PREVIEW ----------------
st.markdown("---")
with st.expander("📄 View Processed Dataset"):
    preview_data = data[['DateTime', 'Location_Name', 'Vehicles', 'Time', 'Day', 'Traffic']].head(50)
    st.dataframe(preview_data, use_container_width=True)

# ---------------- FOOTER ----------------
st.markdown("---")
st.markdown(
    '<div class="footer-note">Built using Python, Pandas, Scikit-learn, Matplotlib, and Streamlit.</div>',
    unsafe_allow_html=True
)