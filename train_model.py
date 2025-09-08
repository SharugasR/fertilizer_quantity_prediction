
import os
import pandas as pd
from fertilizer_prediction_model import FertilizerPredictionModel, prepare_data
import matplotlib.pyplot as plt
import subprocess

def download_kaggle_dataset(dataset, download_path="data"):
    """
    Download dataset from Kaggle using Kaggle API
    """
    print(f"Downloading Kaggle dataset: {dataset}")
    os.makedirs(download_path, exist_ok=True)
    # Download using Kaggle CLI
    result = subprocess.run([
        "kaggle", "datasets", "download", "-d", dataset, "-p", download_path, "--unzip"
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError("Kaggle download failed. Make sure Kaggle API is installed and configured.")
    print("✅ Downloaded and extracted dataset.")

def train_model():
    """
    Train the model with real data from Kaggle
    """
    print("🚀 Training FertilizerAI Model (Kaggle Data)")
    print("=" * 50)

    # Download dataset from Kaggle (default: PlantVillage)
    kaggle_dataset = "plantvillage/plantvillage-dataset"
    download_kaggle_dataset(kaggle_dataset, download_path="data")

    # Load dataset CSV (update filename as needed)
    # You may need to adjust the CSV filename and preprocessing for your use case
    df = pd.read_csv("data/metadata.csv")

    # Prepare data
    print("\nPreparing data...")
    train_df, val_df, test_df, label_encoder, quantity_scaler = prepare_data(df)

    # Initialize model
    print("\nInitializing model...")
    model = FertilizerPredictionModel(img_size=(224, 224), num_fertilizer_types=8)
    model.build_model()
    model.compile_model(learning_rate=0.001)

    # Create data generators
    print("\nCreating data generators...")
    train_gen, val_gen = model.create_data_generators(train_df, val_df, batch_size=16)

    # Train model
    print("\nTraining model...")
    try:
        history = model.train(train_gen, val_gen, epochs=20, fine_tune_epochs=10)
        # Save trained model
        print("\nSaving trained model...")
        model.save_model('fertilizer_prediction_model')
        # Plot training history
        model.plot_training_history(history)
        plt.savefig('training_history.png')
        print("\n✅ Training completed successfully!")
        print("📊 Training history saved as 'training_history.png'")
        return True
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        return False

if __name__ == "__main__":
    train_model()

def train_model():
    """
    Train the model with realistic data
    """
    print("🚀 Training FertilizerAI Model")
    print("=" * 50)
    
    # Create realistic dataset
    df = create_realistic_dataset(num_samples=2000)
    
    # Prepare data
    print("\nPreparing data...")
    train_df, val_df, test_df, label_encoder, quantity_scaler = prepare_data(df)
    
    # Initialize model
    print("\nInitializing model...")
    model = FertilizerPredictionModel(img_size=(224, 224), num_fertilizer_types=8)
    model.build_model()
    model.compile_model(learning_rate=0.001)
    
    # Create data generators
    print("\nCreating data generators...")
    train_gen, val_gen = model.create_data_generators(train_df, val_df, batch_size=16)
    
    # Train model
    print("\nTraining model...")
    try:
        history = model.train(train_gen, val_gen, epochs=20, fine_tune_epochs=10)
        
        # Save trained model
        print("\nSaving trained model...")
        model.save_model('fertilizer_prediction_model')
        
        # Test predictions
        print("\nTesting predictions...")
        test_predictions = []
        for i in range(5):
            test_img = f"realistic_dataset/images/plant_{i:04d}.jpg"
            if os.path.exists(test_img):
                prediction = model.predict_single_image(test_img)
                test_predictions.append(prediction)
                print(f"Test {i+1}: {prediction['fertilizer_type']} - {prediction['fertilizer_quantity']:.1f}g (Conf: {prediction['confidence']:.1%})")
        
        # Plot training history
        model.plot_training_history(history)
        plt.savefig('training_history.png')
        print("\n✅ Training completed successfully!")
        print("📊 Training history saved as 'training_history.png'")
        
        # Clean up
        import shutil
        if os.path.exists('realistic_dataset'):
            shutil.rmtree('realistic_dataset')
        
        return True
        
    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        return False

if __name__ == "__main__":
    train_model()
"""
Complete Training Script for Fertilizer Prediction Model
Author: AI Assistant
Date: 2025

This script provides a comprehensive training pipeline for the fertilizer prediction model.
"""

import os
import sys
import argparse
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
