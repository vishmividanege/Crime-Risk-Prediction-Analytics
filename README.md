Project Name : ***CrimePulse AI – Chicago***

Concept : **AI-Powered Chicago Crime Risk Prediction & Analytics Platform**

**Project Overview:**
Developed an **end-to-end AI-driven crime risk prediction and analytics platform** to help city planners, law enforcement agencies, and analysts identify high-risk areas in Chicago. The project combines **data preprocessing, machine learning, natural language processing (NLP), and interactive geospatial visualization** into a single, deployable system.

**Problem Statement:**
Crime monitoring and prevention is a critical challenge for urban areas. Traditional reporting systems provide historical data but lack predictive insights. The goal of this project was to **predict the likelihood of crime incidents based on historical patterns** and present the results in an **interactive, user-friendly dashboard** for actionable decision-making.

**Dataset:**

* Historical crime data from the **City of Chicago’s public dataset** (2001–2017).
* Key features used: Community Area, Date/Time, Primary Type, Description, Hour, Weekday.
* Data preprocessing included cleaning, normalization, and feature engineering.

**Methodology:**

1. **Data Processing:**

   * Cleaned textual fields (crime type, description) and converted to uppercase for standardization.
   * Extracted temporal features (hour, weekday).

2. **Feature Engineering & NLP:**

   * Applied **TF-IDF vectorization** to crime type and description.
   * Reduced dimensionality using **Truncated SVD** for faster computation and better generalization.

3. **Machine Learning Model:**

   * Trained a **supervised ML regression model** (Random Forest Regressor) to predict crime risk scores for each community area.
   * Combined **textual, temporal, and categorical features** for accurate predictions.

4. **Visualization & Dashboard:**

   * Built an **interactive Streamlit dashboard** with three main components:

     * **Prediction Tab:** Input crime details and receive a **color-coded risk score**.
     * **Map Tab:** Dynamic **Folium map** visualizing high-risk areas with circle markers.
     * **Statistics Tab:** Colored cards and bar charts displaying **community-level risk scores**.
   * Modern UI/UX with **sidebar input forms, colored tabs, and AI-style metrics**.

**Technologies Used:**
Python | Streamlit | Scikit-learn | Pandas | Numpy | TfidfVectorizer | TruncatedSVD | Folium | Joblib | CSS

**Project Outcomes / Impact:**

* Created a **deploy-ready AI platform** that predicts crime risk and visualizes results in real time.
* Provides **actionable insights for law enforcement and urban planning**, helping to allocate resources effectively.
* Demonstrates strong **integration of ML, NLP, and geospatial visualization** in a real-world scenario.
* Enhanced understanding of **urban crime patterns** and predictive modeling using historical data.



