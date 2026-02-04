

import streamlit as st
import pandas as pd
import folium
import joblib
from scipy.sparse import hstack, csr_matrix
from streamlit_folium import st_folium

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.decomposition import TruncatedSVD


st.set_page_config(page_title="Chicago Crime Risk Dashboard", layout="wide")


st.markdown("""
<style>
/* Main background */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}

/* Sidebar background */
[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #0f2027, #2c5364);
    padding: 20px;
    border-radius: 12px;
}

/* Sidebar form cards */
.stSidebar div[data-testid="stForm"] {
    background: rgba(255,255,255,0.05);
    padding: 15px;
    border-radius: 12px;
}

/* Sidebar header text */
.stSidebar h2, .stSidebar h3 {
    color: #00ffff !important;
}

/* Sidebar input labels */
.stSidebar label {
    color: #ffffff !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #00c6ff, #0072ff);
    color: white;
    border-radius: 30px;
    padding: 0.6em 1.8em;
    font-weight: bold;
}
.stButton > button:hover {
    transform: scale(1.05);
}

/* Risk card */
.risk-card {
    background: rgba(0,0,0,0.5);
    border-radius: 22px;
    padding: 30px;
    text-align: center;
    margin-top: 20px;
}

/* Statistics Cards */
.stats-card {
    background: rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 16px;
    text-align: center;
    margin: 5px;
    color: white;
    font-weight: 600;
}

/* Tab text color */
.stTabs [data-baseweb="tab"] {
    color: white !important;
    font-weight: 600;
    font-size: 16px;
}

/* Selected tab text */
.stTabs [aria-selected="true"] {
    color: #00ffcc !important;
    background: rgba(255,255,255,0.1);
    border-radius: 10px;
}

/* Tab hover effect */
.stTabs [data-baseweb="tab"]:hover {
    color: #ffff00 !important;
}
</style>
""", unsafe_allow_html=True)


st.title("🛡️ Crime Risk Dashboard")


@st.cache_resource
def load_artifacts():
    model = joblib.load("artifacts/crime_risk_model.pkl")
    tfidf = joblib.load("artifacts/tfidf.pkl")
    svd = joblib.load("artifacts/svd.pkl")
    ohe = joblib.load("artifacts/ohe.pkl")
    return model, tfidf, svd, ohe

model, tfidf, svd, ohe = load_artifacts()


st.sidebar.header("🔮 Crime Inputs")

with st.sidebar.form(key="input_form"):
    community_area = st.number_input("Community Area (1–77)", 1, 77, 25)
    hour = st.slider("Hour of Day", 0, 23, 12)
    weekday = st.selectbox("Weekday", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
    weekday_num = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"].index(weekday)
    primary_type = st.text_input("Primary Type", "THEFT")
    description = st.text_input("Description", "OVER $500")
    predict_btn = st.form_submit_button("🚨 Predict Risk")


tab1, tab2, tab3 = st.tabs([" Prediction", " Map View", "Statistics"])


with tab1:
    st.subheader("Prediction Result")

    if predict_btn:
        text = (primary_type + " " + description).upper()
        X_text = tfidf.transform([text])
        X_text_svd = svd.transform(X_text)

        if len(ohe.categories_) == 3:
            X_cat = ohe.transform([[str(community_area), str(hour), str(weekday_num)]])
        else:
            X_cat = ohe.transform([[str(hour), str(weekday_num)]])

        X_final = hstack([csr_matrix(X_text_svd), X_cat])
        risk = float(model.predict(X_final)[0])

   
        color = "#13784fbb" if risk < 10 else "#ffcc00" if risk < 40 else "#ff4d4d"

        st.markdown(f"""
        <div class="risk-card">
            <h3>Predicted Crime Risk Score</h3>
            <h1 style="color:{color}; font-size:56px;">{risk:.2f}</h1>
        </div>
        """, unsafe_allow_html=True)

       
        if "markers" not in st.session_state:
            st.session_state["markers"] = []

        st.session_state["markers"].append({
            "lat": 41.8781,
            "lon": -87.6298,
            "risk": risk,
            "community": community_area
        })

    else:
        st.info("Use the sidebar to enter details and predict risk.")


with tab2:
    st.subheader(" Crime Risk Map")
    m = folium.Map(location=[41.8781, -87.6298], zoom_start=11)

    if "markers" in st.session_state:
        for mk in st.session_state["markers"]:
            r = mk["risk"]
            color = "green" if r < 10 else "orange" if r < 40 else "red"
            folium.CircleMarker(
                [mk["lat"], mk["lon"]],
                radius=max(4, min(10, r / 5)),
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.6,
                popup=f"Community {mk['community']}<br>Risk: {r:.2f}"
            ).add_to(m)

    st_folium(m, width=1100, height=520)


with tab3:
    st.subheader("Community Risk Overview")

    df = pd.DataFrame({
        "Community Area": [10,20,30,40,50],
        "Risk Score": [5,20,35,50,70]
    })

    col_count = 5
    cols = st.columns(col_count)
    for i, col in enumerate(cols):
        risk = df["Risk Score"][i]
        color = "#30f9a889" if risk < 10 else "#BDB182" if risk < 40 else "#e49393"
        col.markdown(f"""
        <div class="stats-card" style="background:{color}">
            <h4>Community {df['Community Area'][i]}</h4>
            <h3>{risk}</h3>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Risk Distribution")
    st.bar_chart(df.set_index("Community Area"))
