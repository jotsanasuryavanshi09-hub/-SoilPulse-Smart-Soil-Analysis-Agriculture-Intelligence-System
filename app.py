
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
import os

# ==================================
# PAGE CONFIGURATION
# ==================================

st.set_page_config(
    page_title="SoilPulse | Smart Soil Analysis",
    page_icon="🌱",
    layout="centered"
)

# ==================================
# LOAD MACHINE LEARNING MODEL
# ==================================

MODEL_PATH = "models/crop_model.pkl"

model = None

if os.path.exists(MODEL_PATH):

    try:
        if os.path.getsize(MODEL_PATH) > 0:
            model = joblib.load(MODEL_PATH)
    except Exception:
        model = None

# ==================================
# CUSTOM CSS
# ==================================

st.markdown("""
<style>

.stApp {
    background-color: #f4f8f3;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1, h2, h3 {
    color: #174d35;
}

[data-testid="stMetric"] {
    background: white;
    padding: 12px;
    border-radius: 12px;
    border: 1px solid #dce9dc;
}

.feature-card {
    background-color: white;
    border: 1px solid #dce9dc;
    border-radius: 12px;
    padding: 18px;
    min-height: 125px;
}

.feature-title {
    color: #174d35;
    font-size: 17px;
    font-weight: bold;
}

.feature-description {
    color: #666666;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# ==================================
# SESSION STATE
# ==================================

if "soil_data" not in st.session_state:
    st.session_state.soil_data = None

# ==================================
# HEADER
# ==================================

st.markdown("# 🌱 SoilPulse")

st.markdown(
    "### Smart Soil Monitoring & Crop Recommendation System"
)

st.caption(
    "Analyze soil parameters • Visualize data • Recommend suitable crops"
)

st.divider()

# ==================================
# NAVIGATION
# ==================================

page = st.radio(
    "Navigation",
    [
        "Dashboard",
        "Soil Analysis",
        "Crop Recommendation",
        "About Project"
    ],
    horizontal=True,
    label_visibility="visible"
)

st.divider()

# ==================================
# DASHBOARD
# ==================================

if page == "Dashboard":

    st.subheader("📊 Soil Analysis Dashboard")

    st.caption("Understand your soil. Discover suitable crops.")

    data = st.session_state.soil_data

    if data is None:

        st.info(
            "Please enter soil details in Soil Analysis first."
        )

    else:

        st.success("Soil data submitted successfully!")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Nitrogen (N)", data["N"])
        c2.metric("Phosphorus (P)", data["P"])
        c3.metric("Potassium (K)", data["K"])
        c4.metric("Soil pH", data["ph"])

        c5, c6, c7 = st.columns(3)

        c5.metric(
            "Temperature",
            f'{data["temperature"]} °C'
        )

        c6.metric(
            "Humidity",
            f'{data["humidity"]} %'
        )

        c7.metric(
            "Rainfall",
            f'{data["rainfall"]} mm'
        )

        st.divider()

        st.subheader("🌿 Soil Nutrient Analysis")

        nutrient_df = pd.DataFrame({
            "Parameter": [
                "Nitrogen",
                "Phosphorus",
                "Potassium"
            ],
            "Value": [
                data["N"],
                data["P"],
                data["K"]
            ]
        })

        fig1 = px.bar(
            nutrient_df,
            x="Parameter",
            y="Value",
            color="Parameter",
            title="NPK Nutrient Levels"
        )

        st.plotly_chart(
            fig1,
            use_container_width=True
        )

        st.subheader("🌤️ Environmental Analysis")

        env_df = pd.DataFrame({
            "Parameter": [
                "Temperature",
                "Humidity",
                "Rainfall"
            ],
            "Value": [
                data["temperature"],
                data["humidity"],
                data["rainfall"]
            ]
        })

        fig2 = px.bar(
            env_df,
            x="Parameter",
            y="Value",
            color="Parameter",
            title="Environmental Parameters"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # PROJECT FEATURES

    st.divider()

    st.subheader("Project Features")

    f1, f2, f3 = st.columns(3)

    with f1:
        st.markdown("""
        <div class="feature-card">
        <div class="feature-title">🌍 Soil Analysis</div>
        <p class="feature-description">
        Monitor NPK, pH and soil parameters.
        </p>
        </div>
        """, unsafe_allow_html=True)

    with f2:
        st.markdown("""
        <div class="feature-card">
        <div class="feature-title">🌾 Crop Recommendation</div>
        <p class="feature-description">
        Find suitable crops using Machine Learning.
        </p>
        </div>
        """, unsafe_allow_html=True)

    with f3:
        st.markdown("""
        <div class="feature-card">
        <div class="feature-title">📊 Data Visualization</div>
        <p class="feature-description">
        Visualize soil and environmental data.
        </p>
        </div>
        """, unsafe_allow_html=True)


# ==================================
# SOIL ANALYSIS
# ==================================

elif page == "Soil Analysis":

    st.subheader("🧪 Soil Parameter Input")

    st.write(
        "Enter your soil and environmental values below."
    )

    with st.form("soil_form"):

        col1, col2 = st.columns(2)

        with col1:

            N = st.number_input(
                "Nitrogen (N)",
                min_value=0.0,
                value=50.0
            )

            P = st.number_input(
                "Phosphorus (P)",
                min_value=0.0,
                value=40.0
            )

            K = st.number_input(
                "Potassium (K)",
                min_value=0.0,
                value=40.0
            )

            ph = st.number_input(
                "Soil pH",
                min_value=0.0,
                max_value=14.0,
                value=6.5
            )

        with col2:

            temperature = st.number_input(
                "Temperature (°C)",
                value=25.0
            )

            humidity = st.number_input(
                "Humidity (%)",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

            rainfall = st.number_input(
                "Rainfall (mm)",
                min_value=0.0,
                value=100.0
            )

        submit = st.form_submit_button(
            "Submit Soil Data 🌱"
        )

        if submit:

            st.session_state.soil_data = {
                "N": N,
                "P": P,
                "K": K,
                "temperature": temperature,
                "humidity": humidity,
                "ph": ph,
                "rainfall": rainfall
            }

            st.success(
                "Soil parameters submitted successfully!"
            )


# ==================================
# CROP RECOMMENDATION
# ==================================

elif page == "Crop Recommendation":

    st.subheader("🌾 Crop Recommendation")

    if st.session_state.soil_data is None:

        st.warning(
            "Please submit soil data first."
        )

    elif model is None:

        st.warning(
            "ML Model is not ready. Please train the model first."
        )

    else:

        data = st.session_state.soil_data

        input_data = pd.DataFrame([{
            "N": data["N"],
            "P": data["P"],
            "K": data["K"],
            "temperature": data["temperature"],
            "humidity": data["humidity"],
            "ph": data["ph"],
            "rainfall": data["rainfall"]
        }])

        try:

            prediction = model.predict(input_data)[0]

            st.success(
                "Crop Recommendation Generated Successfully!"
            )

            st.markdown("### 🌾 Recommended Crop")

            st.title(
                f"🌱 {str(prediction).capitalize()}"
            )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_data
                )[0]

                confidence = max(probabilities) * 100

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# ==================================
# ABOUT PROJECT
# ==================================

elif page == "About Project":

    st.subheader("🌱 About SoilPulse")

    st.write("""
    SoilPulse is a soil parameter analysis and crop
    recommendation system developed using Python,
    Machine Learning and Streamlit.

    **Main Features**

    - Soil Parameter Analysis
    - NPK Nutrient Monitoring
    - Environmental Analysis
    - Machine Learning Crop Recommendation
    - Interactive Dashboard

    **Technologies Used**

    Python, Pandas, Scikit-learn, Streamlit and Plotly.

    **Future Scope**

    ESP32-based sensor integration and IoT monitoring.
    """)

    st.success("SoilPulse – Smart Agriculture System")
