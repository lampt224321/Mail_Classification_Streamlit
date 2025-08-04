"""
Data processing utilities for email classification
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
from config import DATA_PATH, TEST_SIZE, RANDOM_SEED, LABEL_ENCODER_PATH


class DataProcessor:
    """Handle data loading, preprocessing, and splitting"""
    
    def __init__(self, data_path=DATA_PATH):
        """
        Initialize data processor
        
        Args:
            data_path (str): Path to the dataset CSV file
        """
        self.data_path = data_path
        self.label_encoder = LabelEncoder()
        self.messages = None
        self.labels = None
        self.encoded_labels = None
        
    def load_data(self):
        """
        Load data from CSV file
        
        Returns:
            tuple: (messages, labels)
        """
        try:
            df = pd.read_csv(self.data_path)
            
            # Validate required columns
            if "Message" not in df.columns or "Category" not in df.columns:
                raise ValueError("CSV must contain 'Message' and 'Category' columns")
            
            self.messages = df["Message"].values.tolist()
            self.labels = df["Category"].values.tolist()
            
            # Encode labels
            self.encoded_labels = self.label_encoder.fit_transform(self.labels)
            
            print(f"Data loaded successfully:")
            print(f"- Total samples: {len(self.messages)}")
            print(f"- Label distribution: {dict(zip(*np.unique(self.labels, return_counts=True)))}")
            
            return self.messages, self.labels
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Data file not found at {self.data_path}")
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
    
    def preprocess_text(self, text):
        """
        Basic text preprocessing
        
        Args:
            text (str): Input text
            
        Returns:
            str: Preprocessed text
        """
        if pd.isna(text):
            return ""
        
        # Convert to string and basic cleaning
        text = str(text).strip()
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def preprocess_messages(self):
        """Preprocess all messages"""
        if self.messages is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        self.messages = [self.preprocess_text(msg) for msg in self.messages]
        print("Messages preprocessed successfully")
    
    def split_data(self, test_size=TEST_SIZE, random_state=RANDOM_SEED):
        """
        Split data into train and test sets
        
        Args:
            test_size (float): Proportion of test data
            random_state (int): Random seed
            
        Returns:
            tuple: (train_indices, test_indices, train_metadata, test_metadata)
        """
        if self.messages is None or self.encoded_labels is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Create indices for splitting
        indices = list(range(len(self.messages)))
        
        # Split indices
        train_indices, test_indices = train_test_split(
            indices,
            test_size=test_size,
            stratify=self.encoded_labels,
            random_state=random_state
        )
        
        # Create metadata
        train_metadata = self._create_metadata(train_indices)
        test_metadata = self._create_metadata(test_indices)
        
        print(f"Data split successfully:")
        print(f"- Train samples: {len(train_indices)}")
        print(f"- Test samples: {len(test_indices)}")
        
        # Print label distribution
        train_labels = [self.encoded_labels[i] for i in train_indices]
        test_labels = [self.encoded_labels[i] for i in test_indices]
        
        print(f"- Train label distribution: {dict(zip(*np.unique(train_labels, return_counts=True)))}")
        print(f"- Test label distribution: {dict(zip(*np.unique(test_labels, return_counts=True)))}")
        
        return train_indices, test_indices, train_metadata, test_metadata
    
    def _create_metadata(self, indices):
        """
        Create metadata for given indices
        
        Args:
            indices (list): List of indices
            
        Returns:
            list: List of metadata dictionaries
        """
        metadata = []
        for i, idx in enumerate(indices):
            metadata.append({
                "index": int(idx),                             # ép kiểu
                "train_index": int(i),                         # ép kiểu
                "message": str(self.messages[idx]),            # phòng hờ
                "label": str(self.labels[idx]),                # phòng hờ
                "label_encoded": int(self.encoded_labels[idx]) # ép kiểu
         })
        return metadata
    
    def save_label_encoder(self, path=LABEL_ENCODER_PATH):
        """
        Save label encoder to file
        
        Args:
            path (str): Path to save the encoder
        """
        if self.label_encoder is None:
            raise ValueError("Label encoder not fitted. Call load_data() first.")
        
        joblib.dump(self.label_encoder, path)
        print(f"Label encoder saved to {path}")
    
    def load_label_encoder(self, path=LABEL_ENCODER_PATH):
        """
        Load label encoder from file
        
        Args:
            path (str): Path to load the encoder from
        """
        try:
            self.label_encoder = joblib.load(path)
            print(f"Label encoder loaded from {path}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Label encoder not found at {path}")
    
    def get_label_mapping(self):
        """
        Get mapping between encoded and original labels
        
        Returns:
            dict: Mapping dictionary
        """
        if self.label_encoder is None:
            raise ValueError("Label encoder not fitted.")
        
        classes = self.label_encoder.classes_
        return {i: classes[i] for i in range(len(classes))}
    
    def validate_data(self):
        """Validate loaded data"""
        if self.messages is None or self.labels is None:
            raise ValueError("Data not loaded")
        
        if len(self.messages) != len(self.labels):
            raise ValueError("Mismatch between messages and labels length")
        
        # Check for empty messages
        empty_messages = sum(1 for msg in self.messages if not msg.strip())
        if empty_messages > 0:
            print(f"Warning: {empty_messages} empty messages found")
        
        print("Data validation passed")