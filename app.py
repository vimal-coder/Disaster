import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import joblib
from PIL import Image
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import os
from dotenv import load_dotenv
import smtplib

# Load environment variables
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

# ---------------------------
# Email Configuration
# ---------------------------

# Use environment variables for better security
sender_email = os.getenv("SENDER_EMAIL")
# This must be a 16-character GOOGLE APP PASSWORD, not your regular password
app_password = os.getenv("APP_PASSWORD") 

# Registered users
registered_users = [
    "vimal0162003@gmail.com",
]

def send_email_alert(disaster_type, safety_message):
    if not sender_email or not app_password:
        st.error("Email credentials not found in .env file.")
        return

    subject = " Disaster Alert Notification"

    message = f"""Subject: {subject}

Disaster Detected: {disaster_type}

Safety Advice:
{safety_message}

Stay safe and follow emergency guidelines.
"""

    try:
        # Connect to Gmail SMTP server
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()  # Secure the connection
        server.login(sender_email, app_password)

        for user in registered_users:
            server.sendmail(sender_email, user, message)

        server.quit()
        st.success("📧 Alert email sent successfully!")

    except Exception as e:
        st.error(f"Email sending failed: {e}")
        st.warning("Tip: Make sure you are using a 16-character 'App Password' from Google, not your regular login password.")


# ---------------------------
# Load Models
# ---------------------------

# Load your pre-trained models
try:
    vgg_model = load_model("vgg16_feature_extractor.h5")
    xgb_model = joblib.load("xgb_classifier.pkl")
except Exception as e:
    st.error(f"Error loading models: {e}")

categories = ["cyclone", "earthquake", "flood", "wildfire"]

# ---------------------------
# Initialize Gemini
# ---------------------------

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

# ---------------------------
# Streamlit UI
# ---------------------------

st.set_page_config(page_title="Disaster Management System", page_icon="⚡")
st.title("⚡ Disaster Prediction and Management System")
st.write("Upload an image to predict the disaster type and get safety advice.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image', width=300)

    if st.button("Predict and Notify"):

        with st.spinner('Analysing disaster...'):
            # Image preprocessing
            img_resized = img.resize((224, 224))
            img_array = image.img_to_array(img_resized)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0

            # Feature extraction
            features = vgg_model.predict(img_array)
            features = features.reshape(features.shape[0], -1)

            # Prediction
            prediction = xgb_model.predict(features)
            predicted_label = categories[prediction[0]]

        st.success(f"Predicted Disaster Type: **{predicted_label.capitalize()}**")

        # Gemini Prompt for safety advice
        prompt_text = (
            f"The model detected a {predicted_label}. "
            f"Provide 3-5 very short but comprehensive safety measures for this disaster. "
            f"Keep the instructions professional and extremely concise using bullet points."
        )

        with st.spinner('Generating safety advice...'):
            response = llm([HumanMessage(content=prompt_text)])
            safety_message = response.content

        st.markdown(safety_message)

        # ---------------------------
        # Send Email Alert
        # ---------------------------
        with st.spinner('Sending alerts to users...'):
            send_email_alert(predicted_label.capitalize(), safety_message)
