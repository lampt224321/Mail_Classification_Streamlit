"""
Training pipeline for email classification model
"""
import sys
import os
import json
from datetime import datetime
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.embedding_model import EmbeddingModel
from models.classifier import KNNClassifier
from utils.data_processor import DataProcessor
from utils.vector_db import VectorDatabase
from config import *


def main():
    """Main training pipeline"""
    print("="*60)
    print("EMAIL CLASSIFICATION TRAINING PIPELINE")
    print("="*60)
    
    # Step 1: Load and preprocess data
    print("\n1. Loading and preprocessing data...")
    data_processor = DataProcessor(DATA_PATH)
    
    try:
        messages, labels = data_processor.load_data()
        data_processor.preprocess_messages()
        data_processor.validate_data()
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Step 2: Split data
    print("\n2. Splitting data...")
    train_indices, test_indices, train_metadata, test_metadata = data_processor.split_data()
    
    # Get train and test messages
    train_messages = [messages[i] for i in train_indices]
    test_messages = [messages[i] for i in test_indices]
    
    # Step 3: Initialize embedding model
    print("\n3. Initializing embedding model...")
    embedding_model = EmbeddingModel(MODEL_NAME)
    
    # Step 4: Generate embeddings
    print("\n4. Generating embeddings...")
    print("Generating training embeddings...")
    train_embeddings = embedding_model.get_embeddings(train_messages, prefix="passage")
    
    print("Generating test embeddings...")
    test_embeddings = embedding_model.get_embeddings(test_messages, prefix="passage")
    
    print(f"Training embeddings shape: {train_embeddings.shape}")
    print(f"Test embeddings shape: {test_embeddings.shape}")
    
    # Step 5: Create vector database
    print("\n5. Creating vector database...")
    vector_db = VectorDatabase(embedding_dim=train_embeddings.shape[1])
    vector_db.create_index(train_embeddings, train_metadata)
    
    # Step 6: Initialize classifier
    print("\n6. Initializing classifier...")
    classifier = KNNClassifier(vector_db.index, train_metadata, embedding_model)
    
    # Step 7: Evaluate model
    print("\n7. Evaluating model...")
    accuracy_results = classifier.evaluate(test_embeddings, test_metadata, DEFAULT_K_VALUES)
    
    print("\nAccuracy Results:")
    print("-" * 30)
    for k, accuracy in accuracy_results.items():
        print(f"Top-{k} accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Step 8: Save model artifacts
    print("\n8. Saving model artifacts...")
    
    # Save vector database
    vector_db.save_index()
    
    # Save label encoder
    data_processor.save_label_encoder()
    
    # Save training results
    results = {
        "timestamp": datetime.now().isoformat(),
        "model_name": MODEL_NAME,
        "dataset_path": DATA_PATH,
        "total_samples": len(messages),
        "train_samples": len(train_indices),
        "test_samples": len(test_indices),
        "embedding_dim": train_embeddings.shape[1],
        "accuracy_results": accuracy_results,
        "best_k": max(accuracy_results.keys(), key=lambda k: accuracy_results[k]),
        "best_accuracy": max(accuracy_results.values()),
        "config": {
            "model_name": MODEL_NAME,
            "batch_size": BATCH_SIZE,
            "max_length": MAX_LENGTH,
            "test_size": TEST_SIZE,
            "random_seed": RANDOM_SEED
        }
    }
    
    results_path = os.path.join(SAVED_MODELS_DIR, "training_results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"Training results saved to {results_path}")
    
    # Step 9: Test sample predictions
    print("\n9. Testing sample predictions...")
    test_samples = [
        "FREE!! Click here to win $1000 NOW! Limited time offer!",
        "Hey, can we meet tomorrow for lunch?",
        "URGENT: Your account will be suspended unless you verify now",
        "Thanks for the meeting today, talk soon!"
    ]
    
    print("\nSample Predictions:")
    print("-" * 50)
    
    for i, sample in enumerate(test_samples, 1):
        prediction, neighbors, confidence = classifier.predict(sample, k=3)
        conf_score = classifier.get_confidence_score(neighbors, confidence)
        
        print(f"\n{i}. Text: '{sample}'")
        print(f"   Prediction: {prediction.upper()}")
        print(f"   Confidence: {conf_score:.3f}")
        print(f"   Vote distribution: {dict(confidence)}")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print(f"Best accuracy: {max(accuracy_results.values())*100:.2f}%")
    print(f"Model artifacts saved to: {SAVED_MODELS_DIR}")
    print("="*60)


def detailed_evaluation(classifier, test_embeddings, test_metadata, k=3):
    """
    Perform detailed evaluation with error analysis
    
    Args:
        classifier: KNN classifier
        test_embeddings: Test embeddings
        test_metadata: Test metadata
        k: Number of neighbors
    """
    print(f"\nDetailed evaluation with k={k}...")
    
    correct = 0
    total = len(test_embeddings)
    errors = []
    predictions_by_label = {}
    
    for i in range(total):
        query_embedding = test_embeddings[i:i+1].astype("float32")
        true_label = test_metadata[i]["label"]
        true_message = test_metadata[i]["message"]
        
        # Get prediction
        scores, indices = classifier.index.search(query_embedding, k)
        
        # Get neighbor predictions
        neighbor_predictions = []
        neighbor_details = []
        
        for j in range(k):
            neighbor_idx = indices[0][j]
            neighbor_data = classifier.train_metadata[neighbor_idx]
            neighbor_label = neighbor_data["label"]
            neighbor_score = float(scores[0][j])
            
            neighbor_predictions.append(neighbor_label)
            neighbor_details.append({
                "label": neighbor_label,
                "message": neighbor_data["message"][:100] + "...",
                "score": neighbor_score
            })
        
        # Majority vote
        from collections import Counter
        label_counts = Counter(neighbor_predictions)
        predicted_label = label_counts.most_common(1)[0][0]
        
        # Track predictions by true label
        if true_label not in predictions_by_label:
            predictions_by_label[true_label] = {"correct": 0, "total": 0, "predicted_as": {}}
        
        predictions_by_label[true_label]["total"] += 1
        
        if predicted_label == true_label:
            correct += 1
            predictions_by_label[true_label]["correct"] += 1
        else:
            # Track error
            if predicted_label not in predictions_by_label[true_label]["predicted_as"]:
                predictions_by_label[true_label]["predicted_as"][predicted_label] = 0
            predictions_by_label[true_label]["predicted_as"][predicted_label] += 1
            
            errors.append({
                "index": int(i),
                "message": true_message,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "neighbors": neighbor_details,
                "confidence": dict(label_counts)
            })
    
    # Print detailed results
    accuracy = correct / total
    print(f"\nOverall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print("\nPer-class Performance:")
    print("-" * 40)
    for label, stats in predictions_by_label.items():
        class_accuracy = stats["correct"] / stats["total"]
        print(f"{label}: {class_accuracy:.4f} ({stats['correct']}/{stats['total']})")
        if stats["predicted_as"]:
            print(f"  Confused with: {stats['predicted_as']}")
    
    # Save detailed results
    detailed_results = {
        "timestamp": datetime.now().isoformat(),
        "k": k,
        "overall_accuracy": accuracy,
        "per_class_performance": predictions_by_label,
        "total_errors": len(errors),
        "errors": errors[:10]  # Save only first 10 errors
    }
    
    error_path = os.path.join(SAVED_MODELS_DIR, f"detailed_evaluation_k{k}.json")
    with open(error_path, 'w', encoding='utf-8') as f:
        json.dump(detailed_results, f, ensure_ascii=False, indent=2)
    
    print(f"Detailed evaluation saved to {error_path}")


if __name__ == "__main__":
    main()