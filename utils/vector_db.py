"""
Vector database operations using FAISS
"""
import faiss
import numpy as np
import json
from config import FAISS_INDEX_PATH, TRAIN_METADATA_PATH


class VectorDatabase:
    """Handle FAISS vector database operations"""
    
    def __init__(self, embedding_dim=768):
        """
        Initialize vector database
        
        Args:
            embedding_dim (int): Dimension of embeddings
        """
        self.embedding_dim = embedding_dim
        self.index = None
        self.metadata = None
    
    def create_index(self, embeddings, metadata=None, index_type="IndexFlatIP"):
        """
        Create FAISS index from embeddings
        
        Args:
            embeddings (np.ndarray): Training embeddings
            metadata (list): Metadata for each embedding
            index_type (str): Type of FAISS index
        """
        # Ensure embeddings are float32
        embeddings = embeddings.astype('float32')
        
        # Create FAISS index
        if index_type == "IndexFlatIP":
            # Inner product for cosine similarity (since embeddings are normalized)
            self.index = faiss.IndexFlatIP(self.embedding_dim)
        elif index_type == "IndexFlatL2":
            # L2 distance
            self.index = faiss.IndexFlatL2(self.embedding_dim)
        else:
            raise ValueError(f"Unsupported index type: {index_type}")
        
        # Add embeddings to index
        self.index.add(embeddings)
        self.metadata = metadata
        
        print(f"FAISS index created with {self.index.ntotal} vectors")
        print(f"Index type: {index_type}")
    
    def search(self, query_embedding, k=5):
        """
        Search for similar vectors
        
        Args:
            query_embedding (np.ndarray): Query embedding
            k (int): Number of nearest neighbors
            
        Returns:
            tuple: (scores, indices)
        """
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first.")
        
        # Ensure query is float32 and 2D
        query_embedding = query_embedding.astype('float32')
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        # Search
        scores, indices = self.index.search(query_embedding, k)
        return scores, indices
    
    def save_index(self, index_path=FAISS_INDEX_PATH, metadata_path=TRAIN_METADATA_PATH):
        """
        Save FAISS index and metadata to files
        
        Args:
            index_path (str): Path to save FAISS index
            metadata_path (str): Path to save metadata
        """
        if self.index is None:
            raise ValueError("Index not created. Call create_index() first.")
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        print(f"FAISS index saved to {index_path}")
        
        # Save metadata
        if self.metadata is not None:
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(self.metadata, f, ensure_ascii=False, indent=2)
            print(f"Metadata saved to {metadata_path}")
    
    def load_index(self, index_path=FAISS_INDEX_PATH, metadata_path=TRAIN_METADATA_PATH):
        """
        Load FAISS index and metadata from files
        
        Args:
            index_path (str): Path to FAISS index
            metadata_path (str): Path to metadata
        """
        try:
            # Load FAISS index
            self.index = faiss.read_index(index_path)
            print(f"FAISS index loaded from {index_path}")
            print(f"Index contains {self.index.ntotal} vectors")
            
            # Load metadata
            try:
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    self.metadata = json.load(f)
                print(f"Metadata loaded from {metadata_path}")
            except FileNotFoundError:
                print(f"Warning: Metadata file not found at {metadata_path}")
                self.metadata = None
                
        except Exception as e:
            raise Exception(f"Error loading index: {str(e)}")
    
    def get_stats(self):
        """
        Get statistics about the vector database
        
        Returns:
            dict: Database statistics
        """
        if self.index is None:
            return {"status": "No index loaded"}
        
        stats = {
            "total_vectors": self.index.ntotal,
            "embedding_dimension": self.embedding_dim,
            "index_type": type(self.index).__name__,
            "has_metadata": self.metadata is not None
        }
        
        if self.metadata:
            # Get label distribution from metadata
            labels = [item["label"] for item in self.metadata]
            unique_labels, counts = np.unique(labels, return_counts=True)
            stats["label_distribution"] = dict(zip(unique_labels, counts.tolist()))
        
        return stats
    
    def validate_index(self):
        """Validate the loaded index"""
        if self.index is None:
            raise ValueError("No index loaded")
        
        if self.metadata and len(self.metadata) != self.index.ntotal:
            raise ValueError(
                f"Metadata length ({len(self.metadata)}) doesn't match "
                f"index size ({self.index.ntotal})"
            )
        
        print("Index validation passed")
    
    def create_optimized_index(self, embeddings, metadata=None, use_gpu=False):
        """
        Create optimized FAISS index for large datasets
        
        Args:
            embeddings (np.ndarray): Training embeddings
            metadata (list): Metadata for each embedding
            use_gpu (bool): Whether to use GPU acceleration
        """
        embeddings = embeddings.astype('float32')
        n_vectors, dim = embeddings.shape
        
        # Choose index type based on dataset size
        if n_vectors < 10000:
            # Use flat index for small datasets
            index = faiss.IndexFlatIP(dim)
        else:
            # Use IVF index for larger datasets
            nlist = min(4096, n_vectors // 10)  # Number of clusters
            quantizer = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist)
            
            # Train the index
            index.train(embeddings)
        
        # Use GPU if available and requested
        if use_gpu and faiss.get_num_gpus() > 0:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            print("Using GPU acceleration")
        
        # Add embeddings
        index.add(embeddings)
        self.index = index
        self.metadata = metadata
        
        print(f"Optimized FAISS index created with {self.index.ntotal} vectors")