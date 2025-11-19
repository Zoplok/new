#!/usr/bin/env python3
"""
Complete training pipeline for animal detection system.
This script automates the entire process from dataset preparation to model training.
"""

import os
import sys
import subprocess
import argparse
import json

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
    parser = argparse.ArgumentParser(description='Complete training pipeline for animal detection')
    parser.add_argument('--dataset_path', type=str, default='KaggleDataset', help='Path to raw dataset')
    parser.add_argument('--output_dir', type=str, default='prepared_dataset', help='Output directory for processed data')
    parser.add_argument('--model_type', type=str, choices=['faster_rcnn', 'efficientdet'], default='faster_rcnn', help='Model architecture')
    parser.add_argument('--train_steps', type=int, default=50000, help='Number of training steps')
    parser.add_argument('--skip_setup', action='store_true', help='Skip environment setup')
    parser.add_argument('--skip_preparation', action='store_true', help='Skip dataset preparation')
    
    args = parser.parse_args()
    
    print("🚀 Starting Animal Detection Training Pipeline")
    print(f"📁 Dataset: {args.dataset_path}")
    print(f"🏗️  Model: {args.model_type}")
    print(f"🔢 Training steps: {args.train_steps}")
    
    # Step 1: Environment Setup
    if not args.skip_setup:
        if not run_command("python setup_environment.py", "Environment Setup"):
            print("❌ Environment setup failed. Please check the error above.")
            return
    
    # Step 2: Dataset Preparation
    if not args.skip_preparation:
        # Prepare dataset
        cmd = f"python prepare_dataset.py --dataset_path {args.dataset_path} --output_path {args.output_dir}"
        if not run_command(cmd, "Dataset Preparation"):
            print("❌ Dataset preparation failed.")
            return
        
        # Create TFRecords
        train_cmd = f"python create_tf_records.py --annotation_path {args.output_dir}/annotations/instances_train.json --image_dir {args.output_dir}/images/train --output_path {args.output_dir}/train.record --label_map_path {args.output_dir}/label_map.pbtxt"
        val_cmd = f"python create_tf_records.py --annotation_path {args.output_dir}/annotations/instances_val.json --image_dir {args.output_dir}/images/val --output_path {args.output_dir}/val.record --label_map_path {args.output_dir}/label_map.pbtxt"
        
        if not run_command(train_cmd, "Create Training TFRecord"):
            print("❌ Training TFRecord creation failed.")
            return
            
        if not run_command(val_cmd, "Create Validation TFRecord"):
            print("❌ Validation TFRecord creation failed.")
            return
    
    # Step 3: Model Training
    config_file = f"{args.model_type}_config.config"
    model_dir = f"training_output/{args.model_type}"
    export_dir = f"exported_models/{args.model_type}"
    
    # Update config file with correct paths
    update_config_paths(config_file, args.output_dir, model_dir)
    
    train_cmd = f"python train_model.py --config {config_file} --model_dir {model_dir} --num_train_steps {args.train_steps} --export_dir {export_dir}"
    
    if not run_command(train_cmd, f"Model Training ({args.model_type})"):
        print("❌ Model training failed.")
        return
    
    # Step 4: Evaluation
    eval_cmd = f"python evaluate_model.py --model_dir {export_dir} --image_dir {args.output_dir}/images/test --label_map_path {args.output_dir}/label_map.pbtxt --confidence_threshold 0.5 --output_dir evaluation_results"
    
    if not run_command(eval_cmd, "Model Evaluation"):
        print("❌ Model evaluation failed.")
        return
    
    print("\n🎉 Training pipeline completed successfully!")
    print(f"📂 Model saved to: {export_dir}")
    print(f"📊 Evaluation results: evaluation_results/")
    print(f"\n🔍 To run inference:")
    print(f"python inference.py image --model_dir {export_dir} --label_map_path {args.output_dir}/label_map.pbtxt --input your_image.jpg --output result.jpg")

def update_config_paths(config_file, dataset_dir, model_dir):
    """Update configuration file with correct paths"""
    print(f"Updating {config_file} with correct paths...")
    
    with open(config_file, 'r') as f:
        content = f.read()
    
    # Update paths
    content = content.replace('prepared_dataset/', f'{dataset_dir}/')
    content = content.replace('training_output/', f'{model_dir}/')
    
    with open(config_file, 'w') as f:
        f.write(content)
    
    print("✅ Configuration updated")

if __name__ == "__main__":
    main()
