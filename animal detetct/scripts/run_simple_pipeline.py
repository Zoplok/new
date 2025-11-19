#!/usr/bin/env python3
"""
Complete training pipeline for animal detection system using PyTorch Faster R-CNN.
This script automates the entire process from dataset preparation to model training.
"""

import os
import sys
import subprocess
import argparse

def run_command(cmd, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"COMMAND: {cmd}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
        print("✅ SUCCESS!")
        if result.stdout:
            print("Output:", result.stdout[:500])
        return True
    except subprocess.CalledProcessError as e:
        print("❌ FAILED!")
        print("Error:", e.stderr)
        return False

def main():
    parser = argparse.ArgumentParser(description='PyTorch Faster R-CNN Training Pipeline')
    parser.add_argument('--dataset_path', type=str, default='KaggleDataset', help='Path to raw dataset')
    parser.add_argument('--output_dir', type=str, default='prepared_dataset', help='Output directory for processed data')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--skip_setup', action='store_true', help='Skip environment setup')
    parser.add_argument('--skip_preparation', action='store_true', help='Skip dataset preparation')
    
    args = parser.parse_args()
    
    print("🚀 Starting PyTorch Faster R-CNN Animal Detection Pipeline")
    print(f"📁 Dataset: {args.dataset_path}")
    print(f"🔢 Training epochs: {args.epochs}")
    
    # Step 1: Environment Setup
    if not args.skip_setup:
        if not run_command("pip install -r requirements_simple.txt", "PyTorch Environment Setup"):
            print("❌ Environment setup failed. Please check the error above.")
            return
    
    # Step 2: Dataset Preparation
    if not args.skip_preparation:
        # Prepare dataset
        cmd = f"python prepare_dataset.py --dataset_path {args.dataset_path} --output_path {args.output_dir}"
        if not run_command(cmd, "Dataset Preparation"):
            print("❌ Dataset preparation failed.")
            return
    
    # Step 3: Model Training
    train_cmd = f"python train_pytorch_rcnn.py --mode train --dataset_dir {args.output_dir} --epochs {args.epochs}"
    
    if not run_command(train_cmd, "PyTorch Faster R-CNN Model Training"):
        print("❌ Model training failed.")
        return
    
    print("\n🎉 PyTorch Faster R-CNN training pipeline completed successfully!")
    print(f"📂 Model saved to: animal_detection_model.pth")
    print(f"\n🔍 To run inference:")
    print(f"python train_pytorch_rcnn.py --mode inference --model_path animal_detection_model.pth --input your_image.jpg --output result.jpg")

if __name__ == "__main__":
    main()
