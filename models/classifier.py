"""
K-NN Classifier using FAISS for similarity search
"""
import numpy as np
from collections import Counter
from config import DEFAULT_K


class KNNClassifier:
    """K-Nearest Neighbors classifier using FAISS index"""
    
    def __init__(self, faiss_index, train_metadata, embedding_model):
        """
        Initialize the classifier
        
        Args:
            faiss_index: FAISS index for similarity search
            train_metadata (list): Metadata for training samples
            embedding_model: Model for generating embeddings
        """
        self.index = faiss_index
        self.train_metadata = train_metadata
        self.embedding_model = embedding_model
    
    def predict(self, query_text, k=DEFAULT_K):
        """
        Predict label for a single query text
        
        Args:
            query_text (str): Text to classify
            k (int): Number of nearest neighbors
            
        Returns:
            tuple: (prediction, neighbor_info)
        """
        # Get query embedding
        query_embedding = self.embedding_model.get_single_embedding(
            query_text, prefix="query"
        )
        query_embedding = query_embedding.reshape(1, -1).astype("float32")
        
        # Search in FAISS index
        scores, indices = self.index.search(query_embedding, k)
        
        # Get predictions and neighbor information
        predictions = []
        neighbor_info = []
        
        for i in range(k):
            neighbor_idx = indices[0][i]
            neighbor_score = scores[0][i]
            neighbor_data = self.train_metadata[neighbor_idx]
            
            neighbor_label = neighbor_data["label"]
            neighbor_message = neighbor_data["message"]
            
            predictions.append(neighbor_label)
            neighbor_info.append({
                "score": float(neighbor_score),
                "label": neighbor_label,
                "message": self._truncate_message(neighbor_message, max_length=100)
            })
        
        # Majority vote for final prediction
        label_counts = Counter(predictions)
        final_prediction = label_counts.most_common(1)[0][0]
        
        return final_prediction, neighbor_info, label_counts
    
    def predict_batch(self, texts, k=DEFAULT_K):
        """
        Predict labels for a batch of texts
        
        Args:
            texts (list): List of texts to classify
            k (int): Number of nearest neighbors
            
        Returns:
            list: List of predictions
        """
        results = []
        for text in texts:
            prediction, _, _ = self.predict(text, k)
            results.append(prediction)
        return results
    
    def evaluate(self, test_embeddings, test_metadata, k_values=None):
        """
        Evaluate classifier accuracy on test data
        
        Args:
            test_embeddings (np.ndarray): Test embeddings
            test_metadata (list): Test metadata
            k_values (list): List of k values to evaluate
            
        Returns:
            dict: Accuracy results for each k value
        """
        if k_values is None:
            k_values = [1, 3, 5]
        
        results = {}
        
        for k in k_values:
            correct = 0
            total = len(test_embeddings)
            
            for i in range(total):
                query_embedding = test_embeddings[i:i+1].astype("float32")
                true_label = test_metadata[i]["label"]
                
                # Search in FAISS index
                scores, indices = self.index.search(query_embedding, k)
                
                # Get predictions from top-k neighbors
                predictions = []
                for j in range(k):
                    neighbor_idx = indices[0][j]
                    neighbor_label = self.train_metadata[neighbor_idx]["label"]
                    predictions.append(neighbor_label)
                
                # Majority vote
                label_counts = Counter(predictions)
                predicted_label = label_counts.most_common(1)[0][0]
                
                if predicted_label == true_label:
                    correct += 1
            
            accuracy = correct / total
            results[k] = accuracy
        
        return results
    
    def _truncate_message(self, message, max_length=100):
        """
        Truncate message to specified length
        
        Args:
            message (str): Original message
            max_length (int): Maximum length
            
        Returns:
            str: Truncated message
        """
        if len(message) <= max_length:
            return message
        return message[:max_length] + "..."
    
    def get_confidence_score(self, neighbor_info, label_counts):
        """
        Calculate confidence score based on neighbors
        
        Args:
            neighbor_info (list): Information about neighbors
            label_counts (Counter): Count of labels
            
        Returns:
            float: Confidence score (0-1)
        """
        # Simple confidence based on majority vote ratio
        total_votes = sum(label_counts.values())
        max_votes = max(label_counts.values())
        confidence = max_votes / total_votes
        
        # Adjust confidence based on similarity scores
        avg_similarity = np.mean([info["score"] for info in neighbor_info])
        adjusted_confidence = confidence * avg_similarity
        
        return min(adjusted_confidence, 1.0)