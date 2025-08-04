"""
Embedding model for text vectorization
"""
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from config import MODEL_NAME, BATCH_SIZE, MAX_LENGTH


class EmbeddingModel:
    """Text embedding model using pre-trained transformers"""
    
    def __init__(self, model_name=MODEL_NAME):
        """
        Initialize the embedding model
        
        Args:
            model_name (str): Name of the pre-trained model
        """
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Set device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"Model loaded on {self.device}")
    
    def average_pool(self, last_hidden_states, attention_mask):
        """
        Average pooling to convert token embeddings to sentence embedding
        
        Args:
            last_hidden_states: Hidden states from the model
            attention_mask: Attention mask
            
        Returns:
            torch.Tensor: Averaged sentence embedding
        """
        last_hidden = last_hidden_states.masked_fill(
            ~attention_mask[..., None].bool(), 0.0
        )
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    
    def get_embeddings(self, texts, batch_size=BATCH_SIZE, prefix="passage"):
        """
        Generate embeddings for a list of texts
        
        Args:
            texts (list): List of text strings
            batch_size (int): Batch size for processing
            prefix (str): Prefix for the text (passage/query)
            
        Returns:
            np.ndarray: Array of embeddings
        """
        embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
            batch_texts = texts[i:i+batch_size]
            
            # Add prefix to texts
            batch_texts_with_prefix = [f"{prefix}: {text}" for text in batch_texts]
            
            # Tokenize
            batch_dict = self.tokenizer(
                batch_texts_with_prefix,
                max_length=MAX_LENGTH,
                padding=True,
                truncation=True,
                return_tensors="pt"
            )
            
            # Move to device
            batch_dict = {k: v.to(self.device) for k, v in batch_dict.items()}
            
            # Generate embeddings
            with torch.no_grad():
                outputs = self.model(**batch_dict)
                batch_embeddings = self.average_pool(
                    outputs.last_hidden_state, 
                    batch_dict["attention_mask"]
                )
                # Normalize embeddings
                batch_embeddings = F.normalize(batch_embeddings, p=2, dim=1)
                embeddings.append(batch_embeddings.cpu().numpy())
        
        return np.vstack(embeddings)
    
    def get_single_embedding(self, text, prefix="query"):
        """
        Generate embedding for a single text
        
        Args:
            text (str): Input text
            prefix (str): Prefix for the text
            
        Returns:
            np.ndarray: Single embedding vector
        """
        return self.get_embeddings([text], batch_size=1, prefix=prefix)[0]