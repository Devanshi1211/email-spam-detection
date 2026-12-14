import streamlit as st
import pickle
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="✉️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS for clean, modern single-page UI
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #F5F3FF 0%, #FAFAFF 55%, #FFFFFF 100%);
    }

    #MainMenu, footer, header[data-testid="stHeader"] {
        visibility: hidden;
        height: 0;
    }

    section[data-testid="stSidebar"] {
        display: none;
    }

    .block-container {
        max-width: 720px;
        padding-top: 2rem !important;
        padding-bottom: 1.5rem !important;
    }

    .hero-header {
        text-align: center;
        margin-bottom: 1.5rem;
    }

    .hero-title {
        font-size: 2.15rem;
        font-weight: 700;
        color: #1E1B4B;
        letter-spacing: -0.025em;
        margin-bottom: 0.35rem;
    }

    .hero-subtitle {
        font-size: 1rem;
        color: #5B587A;
        font-weight: 400;
        margin: 0;
    }

    div[data-testid="stTextArea"] label {
        font-weight: 600;
        font-size: 0.95rem;
        color: #2E2A5E;
        margin-bottom: 0.35rem;
    }

    div[data-testid="stTextArea"] textarea {
        background-color: #FFFFFF;
        border: 1.5px solid #DDD6FE;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        font-size: 0.97rem;
        color: #1F2937;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.06);
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }

    div[data-testid="stTextArea"] textarea:focus {
        border-color: #6366F1;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.15);
    }

    div.stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #5B4FE9 0%, #4338CA 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1.5rem;
        font-size: 1rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        box-shadow: 0 6px 16px rgba(79, 70, 229, 0.24);
        transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease;
        margin-top: 0.35rem;
    }

    div.stButton > button:hover {
        filter: brightness(1.06);
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.3);
        color: #FFFFFF;
    }

    div.stButton > button:active {
        transform: translateY(0);
    }

    .result-card {
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.9rem;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
    }

    .result-spam {
        background-color: #FEF2F2;
        border: 1.5px solid #FECACA;
        border-left: 6px solid #DC2626;
    }

    .result-ham {
        background-color: #ECFDF5;
        border: 1.5px solid #A7F3D0;
        border-left: 6px solid #059669;
    }

    .result-icon {
        font-size: 1.75rem;
        line-height: 1;
    }

    .result-title-spam {
        font-size: 1.15rem;
        font-weight: 700;
        color: #991B1B;
        margin: 0 0 0.15rem 0;
    }

    .result-title-ham {
        font-size: 1.15rem;
        font-weight: 700;
        color: #065F46;
        margin: 0 0 0.15rem 0;
    }

    .result-desc-spam {
        font-size: 0.9rem;
        color: #B91C1C;
        margin: 0;
    }

    .result-desc-ham {
        font-size: 0.9rem;
        color: #047857;
        margin: 0;
    }

    .how-it-works {
        background-color: #FFFFFF;
        border: 1px solid #E9E5FF;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-top: 1.5rem;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.04);
    }

    .how-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #1E1B4B;
        margin: 0 0 0.4rem 0;
    }

    .how-text {
        font-size: 0.86rem;
        color: #4B5563;
        line-height: 1.5;
        margin: 0;
    }
    </style>
""", unsafe_allow_html=True)

# Download required NLTK data (only first time)
nltk.download('punkt')
nltk.download('stopwords')

# Load model and vectorizer
tfidf = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))

st.markdown("""
    <div class="hero-header">
        <div class="hero-title">Email Spam Detection</div>
        <p class="hero-subtitle">Detect whether your message is Spam or Not Spam using Machine Learning.</p>
    </div>
""", unsafe_allow_html=True)

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    text = y
    y = []

    for i in text:
        if i not in stop_words and i not in string.punctuation:
            y.append(i)

    text = y
    y = []

    for i in text:
        y.append(ps.stem(i))

    return " ".join(y)

msg = st.text_area(
    "Enter your message",
    height=155,
    placeholder="Paste or type your email or SMS message here..."
)

if st.button("Predict"):
    transformed_sms = transform_text(msg)
    vector_input = tfidf.transform([transformed_sms])
    result = model.predict(vector_input)[0]

    if result == 1:
        st.markdown("""
            <div class="result-card result-spam">
                <div class="result-icon">🚨</div>
                <div>
                    <div class="result-title-spam">Spam Message</div>
                    <p class="result-desc-spam">This message appears to be spam. Be cautious with links or requests.</p>
                </div>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div class="result-card result-ham">
                <div class="result-icon">✅</div>
                <div>
                    <div class="result-title-ham">Not Spam</div>
                    <p class="result-desc-ham">This message looks safe and legitimate.</p>
                </div>
            </div>
        """, unsafe_allow_html=True)

st.markdown("""
    <div class="how-it-works">
        <div class="how-title">How It Works</div>
        <p class="how-text">
            Your message is cleaned and normalized (lowercasing, tokenization, stopword removal, and stemming),
            converted into numerical features using TF-IDF vectorization, and classified by the trained Machine Learning model.
        </p>
    </div>
""", unsafe_allow_html=True)
