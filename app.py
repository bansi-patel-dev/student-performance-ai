import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Page Config
st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="centered"
)

# Custom CSS Styling
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
        font-size: 16px;
    }
    .stNumberInput input {
        border-radius: 8px;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1 style='text-align: center;'>🎓 Student Performance Prediction</h1>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# Load Data
data = pd.read_csv("data.csv")

# Prepare Data
X = data[["study_hours", "attendance", "assignment_marks"]]
y = data["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

# Sidebar
st.sidebar.title("📊 Model Info")
st.sidebar.write("Model: Logistic Regression")
st.sidebar.write("Accuracy:", round(model.score(X_test, y_test), 2))

# Input Section
st.subheader("Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.number_input("Study Hours", 0, 24, 5)

with col2:
    attendance = st.number_input("Attendance (%)", 0, 100, 75)

assignment_marks = st.slider("Assignment Marks", 0, 100, 50)

st.markdown("")

# Prediction
if st.button("🚀 Predict Result"):
    prediction = model.predict([[study_hours, attendance, assignment_marks]])
    probability = model.predict_proba([[study_hours, attendance, assignment_marks]])

    st.markdown("<hr>", unsafe_allow_html=True)

    if prediction[0] == 1:
        st.success(f"🎉 Student Will PASS")
        st.info(f"Confidence: {round(probability[0][1]*100,2)}%")
    else:
        st.error("❌ Student Will FAIL")
        st.info(f"Confidence: {round(probability[0][0]*100,2)}%")