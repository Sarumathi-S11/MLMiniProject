import streamlit as st
import pandas as pd
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Career AI", page_icon="🚀", layout="wide")

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>
body {
    background-color: #0f172a;
}
.main {
    background: linear-gradient(to right, #141e30, #243b55);
}
h1, h2, h3 {
    color: #00f2fe;
}
.card {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 15px;
    margin: 10px 0;
    box-shadow: 0px 5px 20px rgba(0,0,0,0.3);
}
.stButton>button {
    background: linear-gradient(to right, #00f2fe, #4facfe);
    color: white;
    border-radius: 10px;
    height: 45px;
    width: 100%;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "📊 Analyze"])

# -----------------------------
# Dataset
# -----------------------------
data = {
    "Job Role": [
        "Data Scientist",
        "Web Developer",
        "Machine Learning Engineer",
        "Data Analyst",
        "Software Engineer"
    ],
    "Skills": [
        "python machine learning statistics data analysis",
        "html css javascript react",
        "python deep learning tensorflow ml",
        "excel sql python visualization",
        "java c++ python data structures algorithms"
    ]
}
df = pd.DataFrame(data)

# -----------------------------
# HOME PAGE
# -----------------------------
if page == "🏠 Home":
    st.title("🚀 AI Career Recommendation System")
    st.write("### Find your perfect career path using Machine Learning")

    col1, col2 = st.columns(2)

    with col1:
        st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=200)

    with col2:
        st.write("""
        ✔ Analyze your skills  
        ✔ Find best job roles  
        ✔ Identify skill gaps  
        ✔ Get learning roadmap  
        """)

# -----------------------------
# ANALYZE PAGE
# -----------------------------
elif page == "📊 Analyze":
    st.title("📊 Career Creator")

    user_input = st.text_input("Enter your skills (comma separated)")

    if st.button("🔍 Analyze"):
        if user_input.strip() == "":
            st.warning("Enter skills first!")
        else:
            user_skills = user_input.lower().replace(",", " ")

            all_skills = df["Skills"].tolist()
            all_skills.append(user_skills)

            vectorizer = TfidfVectorizer()
            vectors = vectorizer.fit_transform(all_skills)

            similarity = cosine_similarity(vectors[-1], vectors[:-1])
            scores = similarity.flatten()
            top_indices = scores.argsort()[::-1][:3]

            st.subheader("🎯 Career Matches")

            for i in top_indices:
                role = df.iloc[i]["Job Role"]
                required_skills = df.iloc[i]["Skills"].split()

                user_set = set(user_skills.split())
                gap = set(required_skills) - user_set

                # Progress bar animation
                score_percent = int(scores[i]*100)
                st.markdown(f"### 💼 {role}")
                progress = st.progress(0)

                for j in range(score_percent):
                    time.sleep(0.01)
                    progress.progress(j + 1)

                st.write(f"Match Score: {score_percent}%")
                st.write("Required Skills:", ", ".join(required_skills))
                st.write("Skill Gap:", ", ".join(gap) if gap else "No Gap 🎉")

                st.markdown("---")

            # -----------------------------
            # Chart
            # -----------------------------
            st.subheader("📊 Match Score Comparison")

            chart_data = pd.DataFrame({
                "Job Role": [df.iloc[i]["Job Role"] for i in top_indices],
                "Score": [scores[i]*100 for i in top_indices]
            })

            st.bar_chart(chart_data.set_index("Job Role"))

            # -----------------------------
            # Learning Path
            # -----------------------------
            st.subheader("📚 Learning Path")

            all_gaps = set()
            for i in top_indices:
                required_skills = df.iloc[i]["Skills"].split()
                all_gaps.update(set(required_skills) - set(user_skills.split()))

            if all_gaps:
                for skill in all_gaps:
                    st.success(f"👉 Learn {skill}")
            else:
                st.success("🚀 You are job-ready!")

# -----------------------------
# ABOUT PAGE
# -----------------------------
elif page == "ℹ️ About":
    st.title("ℹ️ About Project")

    st.write("""
    🎯 This project uses Machine Learning to:
    
    - Analyze user skills  
    - Recommend career paths  
    - Identify missing skills  
    - Suggest learning roadmap  
    
    🧠 Technologies Used:
    - Python  
    - Streamlit  
    - Scikit-learn  
    - TF-IDF + Cosine Similarity  
    
    🚀 Developed as a Mini Project
    """)