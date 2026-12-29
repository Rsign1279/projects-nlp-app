import streamlit as st
import numpy as np
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

# Page configuration
st.set_page_config(
    page_title="BBC News Classifier",
    page_icon="📰",
    layout="wide"
)

# Title and description
st.title("📰 BBC News Category Classifier")
st.markdown("---")
st.markdown("""
This app classifies news articles into one of four categories:
- 🌍 **World**
- ⚽ **Sports**
- 💼 **Business**
- 🔬 **Science/Technology**
""")

# Category mapping
CATEGORY_MAPPING = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Science/Technology"
}

CATEGORY_EMOJIS = {
    1: "🌍",
    2: "⚽",
    3: "💼",
    4: "🔬"
}

@st.cache_resource
def load_model_and_vectorizer():
    """Load the trained model and create/fit the vectorizer from the dataset."""
    try:
        # Load the model
        with open("NLP_Model.h5", "rb") as f:
            model = pickle.load(f)
        
        # Load dataset to recreate the vectorizer (since it wasn't saved)
        df = pd.read_csv("bbc_news.csv")
        df["Text"] = df["Title"] + " " + df["Description"]
        x = df["Text"]
        
        # Create and fit the vectorizer with the same parameters as training
        vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
        vectorizer.fit(x)
        
        return model, vectorizer
    except FileNotFoundError as e:
        st.error(f"Error loading files: {e}")
        st.stop()
    except Exception as e:
        st.error(f"An error occurred: {e}")
        st.stop()

# Load model and vectorizer
model, vectorizer = load_model_and_vectorizer()

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This NLP model uses:
    - **Multinomial Naive Bayes** classifier
    - **TF-IDF Vectorization** for text preprocessing
    - Trained on **BBC News dataset** with ~88% accuracy
    """)
    
    st.header("📝 How to use")
    st.markdown("""
    1. Enter a news snippet in the text area
    2. Click the 'Classify' button
    3. View the predicted category
    """)

# Initialize session state for examples
if 'example_text' not in st.session_state:
    st.session_state.example_text = ""

# Main input area
st.subheader("Enter News Text")
user_input = st.text_area(
    "Paste or type your news article snippet here:",
    height=200,
    value=st.session_state.example_text,
    placeholder="Example: Ask ChatGPT whether AI will replace humans in the customer service industry..."
)

# Prediction button and logic
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🔍 Classify News", type="primary", use_container_width=True)

if predict_button:
    if user_input.strip():
        try:
            # Transform user input
            user_input_vector = vectorizer.transform([user_input])
            
            # Make prediction
            prediction_num = model.predict(user_input_vector)[0]
            prediction_prob = model.predict_proba(user_input_vector)[0]
            
            # Get category name
            category_name = CATEGORY_MAPPING[prediction_num]
            emoji = CATEGORY_EMOJIS[prediction_num]
            
            # Display results
            st.markdown("---")
            st.subheader("🎯 Prediction Result")
            
            # Main prediction display
            st.markdown(f"""
            <div style='text-align: center; padding: 20px; background-color: #f0f2f6; border-radius: 10px; margin: 20px 0;'>
                <h2>{emoji} {category_name}</h2>
                <p style='font-size: 18px; color: #666;'>Confidence: {prediction_prob[prediction_num - 1]*100:.2f}%</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Probability breakdown
            with st.expander("📊 View all category probabilities"):
                prob_df = pd.DataFrame({
                    'Category': [CATEGORY_MAPPING[i+1] for i in range(len(prediction_prob))],
                    'Probability (%)': [prob*100 for prob in prediction_prob]
                }).sort_values('Probability (%)', ascending=False)
                
                st.bar_chart(prob_df.set_index('Category'))
                st.dataframe(prob_df.style.background_gradient(subset=['Probability (%)'], cmap='YlGnBu'), use_container_width=True)
            
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
    else:
        st.warning("⚠️ Please enter some text to classify!")

# Example section
with st.expander("💡 Try these examples"):
    examples = {
        "Technology": "Ask ChatGPT whether AI will replace humans in the customer service industry, and it will offer a diplomatic answer, the summary of which is 'they will work side by side'. Humans though, are not so optimistic.",
        "Sports": "With the supply of attractive pitching options dwindling rapidly, the New York Yankees filled a void by agreeing to a one-year contract with Matt Clement on Tuesday.",
        "Business": "EBay plans to buy the apartment and home rental marketplace Rent.com for $415 million in cash, expanding the online auctioneer's presence in the real estate market.",
        "World": "Ukrainian presidential candidate Viktor Yushchenko appeared headed for victory Monday in an election re-run, according to exit polls."
    }
    
    for category, example_text in examples.items():
        st.markdown(f"**{category}:**")
        st.code(example_text, language=None)
        if st.button(f"Use this example", key=f"example_{category}"):
            st.session_state.example_text = example_text
            st.rerun()

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>Built with Streamlit 🤖 | NLP Classification Model</div>",
    unsafe_allow_html=True
)