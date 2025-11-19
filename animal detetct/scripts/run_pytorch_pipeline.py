#!/usr/bin/env python3
"""
Complete training pipeline for animal detection system using PyTorch and Detectron2.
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
    parser = argparse.ArgumentParser(description='PyTorch Detectron2 Training Pipeline')
    parser.add_argument('--dataset_path', type=str, default='KaggleDataset', help='Path to raw dataset')
    parser.add_argument('--output_dir', type=str, default='prepared_dataset', help='Output directory for processed data')
    parser.add_argument('--train_steps', type=int, default=10000, help='Number of training steps')
    parser.add_argument('--skip_setup', action='store_true', help='Skip environment setup')
    parser.add_argument('--skip_preparation', action='store_true', help='Skip dataset preparation')
    
    args = parser.parse_args()
    
    print("🚀 Starting PyTorch Detectron2 Animal Detection Pipeline")
    print(f"📁 Dataset: {args.dataset_path}")
    print(f"🔢 Training steps: {args.train_steps}")
    
    # Step 1: Environment Setup
    if not args.skip_setup:
        if not run_command("python setup_pytorch_environment.py", "PyTorch Environment Setup"):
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
    model_output_dir = "detectron2_output"
    train_cmd = f"python train_detectron2.py --mode train --dataset_dir {args.output_dir} --output_dir {model_output_dir}"
    
    if not run_command(train_cmd, "Detectron2 Model Training"):
        print("❌ Model training failed.")
        return
    
    print("\n🎉 PyTorch Detectron2 training pipeline completed successfully!")
    print(f"📂 Model saved to: {model_output_dir}")
    print(f"\n🔍 To run inference:")
    print(f"python train_detectron2.py --mode inference --model_path {model_output_dir}/model_final.pth --config_path {model_output_dir}/config.yaml --input your_image.jpg --output result.jpg")

if __name__ == "__main__":
    main()
