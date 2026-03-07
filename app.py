import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# ---------------- LOGIN SYSTEM ---------------- #

users = {
    "admin": "1234",
    "student": "pass"
}

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.title("🔐 Login - Student Performance AI")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):

        if username in users and users[username] == password:
            st.session_state.logged_in = True
            st.success("Login Successful")
            st.rerun()

        else:
            st.error("Invalid Username or Password")

    st.stop()

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="centered"
)

# ---------------- CUSTOM CSS ---------------- #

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

# ---------------- TITLE ---------------- #

st.markdown("<h1 style='text-align:center;'>🎓 Student Performance Prediction</h1>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ---------------- LOAD DATA ---------------- #

data = pd.read_csv("data.csv")

X = data[["study_hours", "attendance", "assignment_marks"]]
y = data["result"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = round(model.score(X_test, y_test), 2)

# ---------------- SIDEBAR ---------------- #

st.sidebar.title("📊 Model Info")
st.sidebar.write("Model: Logistic Regression")
st.sidebar.write("Accuracy:", accuracy)

# Dashboard metrics
if "history" not in st.session_state:
    st.session_state.history = []

st.sidebar.write("Predictions Made:", len(st.session_state.history))

# ---------------- INPUT SECTION ---------------- #

st.subheader("Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.number_input("Study Hours", 0, 24, 5)

with col2:
    attendance = st.number_input("Attendance (%)", 0, 100, 75)

assignment_marks = st.slider("Assignment Marks", 0, 100, 50)

st.markdown("")

# ---------------- PREDICTION ---------------- #

if st.button("🚀 Predict Result"):

    prediction = model.predict([[study_hours, attendance, assignment_marks]])
    probability = model.predict_proba([[study_hours, attendance, assignment_marks]])

    st.markdown("<hr>", unsafe_allow_html=True)

    if prediction[0] == 1:
        result = "PASS"
        confidence = round(probability[0][1]*100,2)

        st.success("🎉 Student Will PASS")
        st.info(f"Confidence: {confidence}%")

    else:
        result = "FAIL"
        confidence = round(probability[0][0]*100,2)

        st.error("❌ Student Will FAIL")
        st.info(f"Confidence: {confidence}%")

    # Save History
    st.session_state.history.append({
        "Study Hours": study_hours,
        "Attendance": attendance,
        "Assignment": assignment_marks,
        "Result": result,
        "Confidence": confidence
    })

# ---------------- ANALYTICS GRAPH ---------------- #

st.markdown("---")

st.subheader("📊 Student Input Analytics")

graph_data = pd.DataFrame({
    "Feature": ["Study Hours","Attendance","Assignment Marks"],
    "Value": [study_hours, attendance, assignment_marks]
})

fig = px.bar(graph_data,
             x="Feature",
             y="Value",
             color="Feature",
             title="Student Input Analysis")

st.plotly_chart(fig)

# ---------------- HISTORY TABLE ---------------- #

st.subheader("📁 Prediction History")

history_df = pd.DataFrame(st.session_state.history)

st.dataframe(history_df)

# ---------------- DOWNLOAD REPORT ---------------- #

if not history_df.empty:

    csv = history_df.to_csv(index=False)

    st.download_button(
        label="⬇ Download Prediction Report",
        data=csv,
        file_name="student_predictions.csv",
        mime="text/csv"
    )

# ---------------- RESET BUTTON ---------------- #

if st.button("Reset Inputs"):
    st.rerun()