"""
Streamlit web application for email spam classification
"""
import streamlit as st
import json
import os
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime

from models.embedding_model import EmbeddingModel
from models.classifier import KNNClassifier
from utils.data_processor import DataProcessor
from utils.vector_db import VectorDatabase
from config import *


@st.cache_resource
def load_model_artifacts():
    """Load all model artifacts (cached for performance)"""
    try:
        # Load vector database
        vector_db = VectorDatabase()
        vector_db.load_index()
        
        # Load label encoder
        data_processor = DataProcessor()
        data_processor.load_label_encoder()
        
        # Load embedding model
        embedding_model = EmbeddingModel()
        
        # Create classifier
        classifier = KNNClassifier(vector_db.index, vector_db.metadata, embedding_model)
        
        return classifier, vector_db, data_processor, True
        
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None, False


def load_training_results():
    """Load training results if available"""
    results_path = os.path.join(SAVED_MODELS_DIR, "training_results.json")
    try:
        with open(results_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def main():
    """Main Streamlit application"""
    
    # Page configuration
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon=PAGE_ICON,
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for better styling
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
        font-size: 1.2rem;
        font-weight: bold;
    }
    .spam-box {
        background-color: #ffebee;
        border: 2px solid #f44336;
        color: #d32f2f;
    }
    .ham-box {
        background-color: #e8f5e8;
        border: 2px solid #4caf50;
        color: #388e3c;
    }
    .confidence-high { color: #4caf50; }
    .confidence-medium { color: #ff9800; }
    .confidence-low { color: #f44336; }
    </style>
    """, unsafe_allow_html=True)
    
    # Main header
    st.markdown('<h1 class="main-header">📧 Email Spam Classification</h1>', unsafe_allow_html=True)
    
    # Load model artifacts
    classifier, vector_db, data_processor, model_loaded = load_model_artifacts()
    
    if not model_loaded:
        st.error("⚠️ Model not loaded. Please train the model first by running `python training/train_model.py`")
        st.stop()
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Settings")
        
        # K parameter
        k_value = st.slider("Number of neighbors (k)", min_value=1, max_value=10, value=DEFAULT_K)
        
        st.divider()
        
        # Model information
        st.header("📊 Model Info")
        if vector_db:
            stats = vector_db.get_stats()
            st.metric("Total Training Samples", stats.get("total_vectors", "N/A"))
            st.metric("Embedding Dimension", stats.get("embedding_dimension", "N/A"))
            
            # Label distribution
            if "label_distribution" in stats:
                st.subheader("Label Distribution")
                for label, count in stats["label_distribution"].items():
                    st.write(f"**{label}**: {count}")
        
        st.divider()
        
        # Training results
        training_results = load_training_results()
        if training_results:
            st.header("🎯 Model Performance")
            st.metric("Best Accuracy", f"{training_results['best_accuracy']*100:.2f}%")
            st.metric("Best K", training_results['best_k'])
            
            # Accuracy by K
            if st.checkbox("Show accuracy details"):
                acc_data = training_results['accuracy_results']
                k_values = list(acc_data.keys())
                accuracies = [acc_data[str(k)] * 100 for k in k_values]
                
                fig = px.line(x=k_values, y=accuracies, markers=True,
                             title="Accuracy vs K",
                             labels={"x": "K Value", "y": "Accuracy (%)"})
                st.plotly_chart(fig, use_container_width=True)
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("✉️ Classify Your Email")
        
        # Text input
        user_input = st.text_area(
            "Enter email text to classify:",
            height=150,
            placeholder="Enter your email text here...",
            value=st.session_state.get("user_input", "")
        )
        
        # Classify button
        if st.button("🔍 Classify Email", type="primary", use_container_width=True):
            if user_input.strip():
                with st.spinner("Analyzing email..."):
                    # Get prediction
                    prediction, neighbors, label_counts = classifier.predict(user_input, k=k_value)
                    confidence_score = classifier.get_confidence_score(neighbors, label_counts)
                    
                    # Display prediction
                    css_class = "spam-box" if prediction.lower() == "spam" else "ham-box"
                    emoji = "🚫" if prediction.lower() == "spam" else "✅"
                    
                    st.markdown(f"""
                    <div class="prediction-box {css_class}">
                        {emoji} This email is classified as: <strong>{prediction.upper()}</strong>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Confidence score
                    if confidence_score >= 0.8:
                        conf_class = "confidence-high"
                        conf_text = "High"
                    elif confidence_score >= 0.6:
                        conf_class = "confidence-medium"
                        conf_text = "Medium"
                    else:
                        conf_class = "confidence-low"
                        conf_text = "Low"
                    
                    st.markdown(f"""
                    <p style="text-align: center; font-size: 1.1rem;">
                        Confidence: <span class="{conf_class}"><strong>{conf_text}</strong></span> 
                        ({confidence_score:.3f})
                    </p>
                    """, unsafe_allow_html=True)
                    
                    # Voting details
                    st.subheader("🗳️ Neighbor Votes")
                    vote_data = dict(label_counts)
                    
                    # Create pie chart for votes
                    fig_pie = px.pie(
                        values=list(vote_data.values()),
                        names=list(vote_data.keys()),
                        title=f"Vote Distribution (k={k_value})"
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
                    # Detailed neighbors
                    with st.expander("🔍 View Similar Examples", expanded=False):
                        for i, neighbor in enumerate(neighbors, 1):
                            st.write(f"**{i}. Similarity: {neighbor['score']:.4f} | Label: {neighbor['label']}**")
                            st.write(f"Text: {neighbor['message']}")
                            st.divider()
            else:
                st.warning("Please enter some text to classify.")
    
    with col2:
        st.header("📈 Quick Stats")
        
        # Example emails for testing
        st.subheader("🧪 Try These Examples")
        
        example_emails = {
            "Spam Example 1": "FREE!! Click here to win $1000 NOW! Limited time offer!",
            "Spam Example 2": "URGENT: Your account will be suspended unless you verify your details immediately",
            "Ham Example 1": "Hey, can we meet tomorrow for lunch? Let me know what works for you.",
            "Ham Example 2": "Thanks for the great meeting today. I'll send you the documents we discussed."
        }
        
        for label, example in example_emails.items():
            if st.button(f"📝 {label}", key=label, use_container_width=True):
                st.session_state.example_text = example
        
        # Fill text area with selected example
        if 'example_text' in st.session_state:
            st.code(st.session_state.example_text)
            if st.button("📋 Use This Example", use_container_width=True):
                st.session_state["user_input"] = st.session_state.example_text  # Gán vào input
                st.rerun()

        st.divider()
        
        # Classification tips
        st.subheader("💡 Classification Tips")
        st.info("""
        **Spam indicators:**
        - Urgent language
        - Money/prize offers
        - Suspicious links
        - ALL CAPS text
        - Poor grammar
        
        **Ham indicators:**
        - Personal tone
        - Specific details
        - Professional language
        - Known contacts
        """)
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>📧 Email Spam Classification System | Built with Streamlit & FAISS</p>
        <p>Model: {model_name} | Embedding Dimension: {embedding_dim}</p>
    </div>
    """.format(
        model_name=MODEL_NAME,
        embedding_dim=vector_db.get_stats().get("embedding_dimension", "N/A") if vector_db else "N/A"
    ), unsafe_allow_html=True)


def create_batch_classification_page():
    """Create a page for batch classification"""
    st.header("📊 Batch Classification")
    
    uploaded_file = st.file_uploader("Upload CSV file with emails", type=['csv'])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:")
        st.dataframe(df.head())
        
        if 'Message' in df.columns:
            if st.button("Classify All Emails"):
                classifier, _, _, model_loaded = load_model_artifacts()
                
                if model_loaded:
                    with st.spinner("Classifying emails..."):
                        predictions = classifier.predict_batch(df['Message'].tolist())
                        df['Predicted_Label'] = predictions
                        
                        st.success("Classification completed!")
                        st.dataframe(df)
                        
                        # Download results
                        csv = df.to_csv(index=False)
                        st.download_button(
                            label="Download Results",
                            data=csv,
                            file_name=f"classified_emails_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv"
                        )
                else:
                    st.error("Model not loaded!")
        else:
            st.error("CSV must contain a 'Message' column")


# Navigation
if __name__ == "__main__":
    # Add navigation
    page = st.sidebar.selectbox("Navigate", ["Single Classification", "Batch Classification"])
    
    if page == "Single Classification":
        main()
    else:
        create_batch_classification_page()