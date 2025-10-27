import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

# -----------------------------------------------------------
# 🌆 Streamlit Page Setup
# -----------------------------------------------------------
st.set_page_config(page_title="Air Quality Prediction", page_icon="🌫️", layout="centered")

st.markdown("""
    <style>
        /* Background gradient */
        body {
            background: linear-gradient(135deg, #141E30, #243B55);
            color: white;
            font-family: 'Poppins', sans-serif;
        }
        .main {
            padding: 1rem;
        }
        /* Title */
        h1 {
            text-align: center;
            color: #FF6B6B;
            font-weight: 700;
        }
        /* Input box styling */
        .stNumberInput > div > div > input {
            background-color: #2B2B3C;
            color: white;
            border-radius: 10px;
        }
        .stSelectbox > div > div {
            background-color: #2B2B3C;
            color: white;
            border-radius: 10px;
        }
        /* Predict Button */
        .stButton button {
            background: linear-gradient(90deg, #FF4B2B, #FF416C);
            color: white;
            border: none;
            border-radius: 25px;
            height: 3rem;
            width: 100%;
            font-size: 1rem;
            font-weight: bold;
            box-shadow: 0 4px 15px rgba(255, 75, 75, 0.3);
            transition: all 0.3s ease;
        }
        .stButton button:hover {
            transform: scale(1.05);
        }
        /* Result Card */
        .card {
            background-color: rgba(255, 255, 255, 0.05);
            padding: 1.5rem;
            border-radius: 15px;
            margin-top: 1.5rem;
            box-shadow: 0 0 15px rgba(255,255,255,0.1);
            text-align: center;
        }
    </style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------
# 📂 Load Dataset
# -----------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("city.csv")
    df = df.dropna(subset=['AQI'])
    df = df[['City', 'PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene', 'AQI']]
    return df

df = load_data()

# -----------------------------------------------------------
# 🧠 Model Training
# -----------------------------------------------------------
X = df[['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene','Xylene' ,'Toluene']]
y = df['AQI']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor()
model.fit(X_train, y_train)

# -----------------------------------------------------------
# 🌫️ App UI
# -----------------------------------------------------------
st.title("🌫️ Air Quality Prediction App")
st.markdown("<p style='text-align:center;color:#d1d1d1;'>Estimate your city’s air quality instantly using pollutant data</p>", unsafe_allow_html=True)

city = st.selectbox("🏙️ Select City", sorted(df['City'].unique()))

st.markdown("### 🌬️ Enter Pollutant Levels")
col1, col2 = st.columns(2)
with col1:
    pm25 = st.number_input("PM2.5", min_value=0.0, max_value=1000.0, value=50.0)
    pm10 = st.number_input("PM10", min_value=0.0, max_value=1000.0, value=80.0)
    no = st.number_input("NO", min_value=0.0, max_value=500.0, value=10.0)
    no2 = st.number_input("NO2", min_value=0.0, max_value=500.0, value=20.0)
    nox = st.number_input("NOx", min_value=0.0, max_value=500.0, value=30.0)
    xylene = st.number_input("Xylene", min_value=0.0, max_value=50.0, value=2.0)

with col2:
    nh3 = st.number_input("NH3", min_value=0.0, max_value=500.0, value=25.0)
    co = st.number_input("CO", min_value=0.0, max_value=10.0, value=0.5)
    so2 = st.number_input("SO2", min_value=0.0, max_value=500.0, value=15.0)
    o3 = st.number_input("O3", min_value=0.0, max_value=500.0, value=25.0)
    benzene = st.number_input("Benzene", min_value=0.0, max_value=50.0, value=3.0)
    toluene = st.number_input("Toluene", min_value=0.0, max_value=50.0, value=5.0)

# -----------------------------------------------------------
# 🔮 Prediction
# -----------------------------------------------------------
if st.button("🔍 Predict AQI"):
    sample = np.array([[pm25, pm10, no, no2, nox, nh3, co, so2, o3, benzene, toluene,xylene]])
    predicted_aqi = model.predict(sample)[0]

    # AQI Category
    if predicted_aqi <= 50:
        category, color = "Good", "#00e400"
    elif predicted_aqi <= 100:
        category, color = "Satisfactory", "#9cff9c"
    elif predicted_aqi <= 200:
        category, color = "Moderate", "#ffff00"
    elif predicted_aqi <= 300:
        category, color = "Poor", "#ff7e00"
    elif predicted_aqi <= 400:
        category, color = "Very Poor", "#ff0000"
    else:
        category, color = "Severe", "#7e0023"

    st.markdown(f"""
        <div class="card">
            <h3 style="color:{color};">🌡️ Predicted AQI: {predicted_aqi:.2f}</h3>
            <h4>Category: <span style="color:{color};">{category}</span></h4>
            <p style="color:#ccc;">City: {city}</p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📊 Pollutant Level Visualization")
    fig, ax = plt.subplots(figsize=(6, 4))
    pollutants = ['PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3','Benzene','Toluene','Xylene']
    values = [pm25, pm10, no, no2, nox, nh3, co, so2, o3, benzene, toluene,xylene]
    ax.barh(pollutants, values, color="#FF6B6B")
    ax.set_xlabel('Concentration (µg/m³)', color='white')
    ax.set_title('Pollutant Levels', color='white')
    ax.tick_params(colors='white')
    fig.patch.set_alpha(0)
    ax.set_facecolor('#1E1E2F')
    st.pyplot(fig)
