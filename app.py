
import streamlit as st
import joblib

from preprocessing import clean_text


# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/phishing_model.pkl")


model = load_model()


# Page configuration
st.set_page_config(
    page_title="Phishing Email Detector",
    page_icon="🛡️",
    layout="centered"
)


# Application title
st.title("🛡️ Phishing Email Detector")

st.write(
    "Check whether an email is potentially "
    "Phishing or Safe using Machine Learning."
)

st.divider()


# Email input
email = st.text_area(
    "Paste your email content below:",
    height=200,
    placeholder="Enter email content here..."
)


# Predict button
if st.button("Analyze Email", use_container_width=True):

    if email.strip() == "":
        st.warning("Please enter an email first.")

    else:

        # Clean input
        cleaned_email = clean_text(email)

        # Make prediction
        prediction = model.predict([cleaned_email])[0]

        # Get probability
        probabilities = model.predict_proba(
            [cleaned_email]
        )[0]

        phishing_probability = probabilities[1] * 100

        st.divider()

        if prediction == 1:

            st.error("⚠️ Result: Potential Phishing Email")

            st.write(
                "The model identified patterns "
                "associated with phishing emails."
            )

        else:

            st.success("✅ Result: Likely Safe Email")

            st.write(
                "The model did not classify this email "
                "as phishing."
            )

        st.metric(
            "Estimated phishing probability",
            f"{phishing_probability:.2f}%"
        )

        st.caption(
            "This is a machine-learning estimate, not a "
            "guarantee. Always verify suspicious links "
            "and sender identities independently."
        )


st.divider()

st.caption(
    "Phishing Email Detection System | "
    "Python + Scikit-learn + Streamlit"
)
