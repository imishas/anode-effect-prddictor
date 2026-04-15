import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Anode Effect Predictor", page_icon="⚗️")

st.title("⚗️ Anode Effect Prediction")
st.write("This app uses a Random Forest model to predict whether an anode effect will occur in a Hall–Héroult electrolysis cell based on operating conditions.")

# ------- Training the model -------
# Using cached so it doesnt retrain on every slider move

@st.cache_resource
def train_model():
    np.random.seed(42)
    n = 500

    alumina = np.random.uniform(1, 8, n)
    current_density = np.random.uniform(0.3, 1.5, n)
    temperature = np.random.uniform(940, 1020, n)
    time_since_feed = np.random.uniform(1, 10, n)

    anode_effect = []
    for i in range(n):
        if alumina[i] < 2.0:
            if (time_since_feed[i] > 6) or (temperature[i] < 955) or (current_density[i] > 1.2):
                anode_effect.append(1)
            else:
                anode_effect.append(0)
        else:
            anode_effect.append(0)

    # adding small noise to simulate real world data
    noise = np.random.rand(n)
    for i in range(n):
        if noise[i] < 0.05:
            anode_effect[i] = 1 - anode_effect[i]

    df = pd.DataFrame({
        'Alumina': alumina,
        'CurrentDensity': current_density,
        'Temperature': temperature,
        'Time': time_since_feed,
        'Effect': anode_effect
    })

    X = df[['Alumina', 'CurrentDensity', 'Temperature', 'Time']]
    y = df['Effect']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    return clf, acc

model, model_accuracy = train_model()

st.sidebar.markdown("### Model Info")
st.sidebar.write(f"Algorithm: Random Forest Classifier")
st.sidebar.write(f"Training samples: 400")
st.sidebar.write(f"Test samples: 100")
st.sidebar.write(f"Model Accuracy: **{model_accuracy*100:.1f}%**")

# ------- User Inputs -------

st.markdown("---")
st.subheader("Enter Operating Conditions")

col1, col2 = st.columns(2)

with col1:
    alumina = st.slider("Alumina Concentration (wt%)", 1.0, 8.0, 3.0, step=0.1)
    temperature = st.slider("Bath Temperature (°C)", 940, 1020, 970)

with col2:
    current_density = st.slider("Current Density (A/cm²)", 0.3, 1.5, 0.8, step=0.01)
    time_feed = st.slider("Time Since Last Feed (min)", 1.0, 10.0, 4.0, step=0.1)

# ------- Prediction -------

input_data = pd.DataFrame(
    [[alumina, current_density, temperature, time_feed]],
    columns=['Alumina', 'CurrentDensity', 'Temperature', 'Time']
)

prediction = model.predict(input_data)[0]
confidence = model.predict_proba(input_data)[0]

st.markdown("---")
st.subheader("Prediction Result")

if prediction == 1:
    st.error(f"⚠️ Anode Effect is LIKELY  (Model confidence: {confidence[1]*100:.1f}%)")
else:
    st.success(f"✅ No Anode Effect Predicted  (Model confidence: {confidence[0]*100:.1f}%)")

# ------- Risk Score (same logic as original code) -------

risk = 0
if alumina < 2.0:
    risk += (2.0 - alumina) * 30
if time_feed > 6:
    risk += (time_feed - 6) * 10
if temperature < 955:
    risk += (955 - temperature) * 2
if current_density > 1.2:
    risk += (current_density - 1.2) * 50

risk = min(risk, 100)

st.markdown(f"**Risk Score: {risk:.1f} / 100**")
st.progress(int(risk))

# ------- Parameter Analysis -------

st.markdown("---")
st.subheader("Parameter Analysis")

# Alumina
st.write(f"**Alumina:** {alumina:.2f} wt%  (Critical threshold: < 2.0 wt%)")
if alumina < 2.0:
    st.warning(f"→ Deficit of {2.0 - alumina:.2f} wt% below safe level")
else:
    st.write("→ Within safe range ✓")

# Current Density
st.write(f"**Current Density:** {current_density:.2f} A/cm²  (Risk above 1.2 A/cm²)")
if current_density > 1.2:
    st.warning(f"→ Excess of {current_density - 1.2:.2f} A/cm² above safe limit")
else:
    st.write("→ Within safe range ✓")

# Temperature
st.write(f"**Temperature:** {temperature} °C  (Risk below 955°C)")
if temperature < 955:
    st.warning(f"→ {955 - temperature} °C below optimal")
else:
    st.write("→ Temperature stable ✓")

# Time since feed
st.write(f"**Time Since Feed:** {time_feed:.1f} min  (Risk above 6 min)")
if time_feed > 6:
    st.warning(f"→ Feeding delayed by {time_feed - 6:.1f} min")
else:
    st.write("→ Feeding interval acceptable ✓")

# ------- Recommended Actions -------

st.markdown("---")
st.subheader("Recommended Actions")

actions = []
if alumina < 2.0:
    actions.append(f"Increase alumina by ~{(2.0 - alumina):.2f} wt%")
if time_feed > 6.0:
    actions.append(f"Reduce feed interval by ~{(time_feed - 6):.1f} min")
if temperature < 955:
    actions.append(f"Increase bath temperature by ~{(955 - temperature):.0f} °C")
if current_density > 1.2:
    actions.append(f"Reduce current density by ~{(current_density - 1.2):.2f} A/cm²")

if len(actions) == 0:
    st.write("All parameters are within safe limits. Maintain current conditions.")
else:
    for a in actions:
        st.write(f"• {a}")

# ------- Feature Importance Plot -------

st.markdown("---")
st.subheader("Feature Importance")
st.write("Shows which input parameter has the most influence on the model's prediction.")

features = ['Alumina', 'Current Density', 'Temperature', 'Time Since Feed']
importances = model.feature_importances_

fig, ax = plt.subplots()
ax.barh(features, importances, color='steelblue')
ax.set_xlabel("Importance Score")
ax.set_title("Random Forest - Feature Importance")
plt.tight_layout()
st.pyplot(fig)
plt.close()
