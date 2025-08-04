"""
Configuration file for Email Classification project
"""
import os

# Model Configuration
MODEL_NAME = "intfloat/multilingual-e5-base"
EMBEDDING_DIM = 768  # Dimension of the embedding model
BATCH_SIZE = 32
MAX_LENGTH = 512

# Data Configuration
DATA_PATH = "data/2cls_spam_text_cls.csv"
TEST_SIZE = 0.2
RANDOM_SEED = 42

# File Paths
SAVED_MODELS_DIR = "saved_models"
FAISS_INDEX_PATH = os.path.join(SAVED_MODELS_DIR, "faiss_index.idx")
LABEL_ENCODER_PATH = os.path.join(SAVED_MODELS_DIR, "label_encoder.pkl")
TRAIN_METADATA_PATH = os.path.join(SAVED_MODELS_DIR, "train_metadata.json")
ERROR_ANALYSIS_PATH = os.path.join(SAVED_MODELS_DIR, "error_analysis.json")

# Classification Configuration
DEFAULT_K_VALUES = [1, 3, 5]
DEFAULT_K = 3

# Streamlit Configuration
PAGE_TITLE = "Email Spam Classification"
PAGE_ICON = "📧"

# Create directories if they don't exist
os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
os.makedirs("data", exist_ok=True)