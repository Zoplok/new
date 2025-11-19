#!/usr/bin/env python3
"""
Animal Detection Project - Main Entry Point
This script orchestrates the entire animal detection pipeline including:
- Data preparation
- Model training 
- Inference
- Evaluation
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import pipeline modules with graceful handling
try:
    from data.prepare_dataset import main as prepare_data_main
except ImportError as e:
    print(f"Warning: Could not import prepare_dataset module: {e}")
    prepare_data_main = None

try:
    from training.train_pytorch_rcnn import main as train_pytorch_main
except ImportError as e:
    print(f"Warning: Could not import train_pytorch_rcnn module: {e}")
    train_pytorch_main = None

try:
    from training.train_detectron2 import main as train_detectron2_main
except ImportError as e:
    print(f"Warning: Could not import train_detectron2 module: {e}")
    train_detectron2_main = None

try:
    from inference.inference import main as inference_main
except ImportError as e:
    print(f"Warning: Could not import inference module: {e}")
    inference_main = None

try:
    from evaluation.evaluate_model import main as evaluate_main
except ImportError as e:
    print(f"Warning: Could not import evaluate_model module: {e}")
    evaluate_main = None

# Setup logging
def setup_logging(log_level='INFO'):
    """Setup logging configuration"""
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / 'pipeline.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)

def run_data_preparation(dataset_path="KaggleDataset", output_path="prepared_dataset"):
    """Run data preparation step"""
    logger = logging.getLogger(__name__)
    logger.info("Starting data preparation...")
    
    if prepare_data_main is None:
        logger.error("Data preparation module not available")
        return False
    
    # Update sys.argv for the subprocess
    original_argv = sys.argv
    sys.argv = ['prepare_dataset.py', '--dataset_path', dataset_path, '--output_path', output_path]
    
    try:
        prepare_data_main()
        logger.info("Data preparation completed successfully")
        return True
    except Exception as e:
        logger.error(f"Data preparation failed: {e}")
        return False
    finally:
        sys.argv = original_argv

def run_training(model_type='pytorch'):
    """Run model training step"""
    logger = logging.getLogger(__name__)
    logger.info(f"Starting {model_type} model training...")
    
    # Select appropriate training function
    if model_type == 'pytorch':
        train_func = train_pytorch_main
    elif model_type == 'detectron2':
        train_func = train_detectron2_main
    else:
        logger.error(f"Unknown model type: {model_type}")
        return False
    
    if train_func is None:
        logger.error(f"{model_type} training module not available")
        return False
    
    original_argv = sys.argv
    
    try:
        if model_type == 'pytorch':
            sys.argv = ['train_pytorch_rcnn.py', '--mode', 'train', '--dataset_dir', 'prepared_dataset', '--epochs', '10']
        elif model_type == 'detectron2':
            sys.argv = ['train_detectron2.py', '--mode', 'train']
            
        train_func()
        logger.info(f"{model_type} training completed successfully")
        return True
    except Exception as e:
        logger.error(f"{model_type} training failed: {e}")
        return False
    finally:
        sys.argv = original_argv

def run_inference(model_path, image_path):
    """Run inference step"""
    logger = logging.getLogger(__name__)
    logger.info("Starting inference...")
    
    if inference_main is None:
        logger.error("Inference module not available")
        return False
    
    original_argv = sys.argv
    sys.argv = ['inference.py', '--model', model_path, '--image', image_path]
    
    try:
        inference_main()
        logger.info("Inference completed successfully")
        return True
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        return False
    finally:
        sys.argv = original_argv

def run_evaluation(model_path, test_data):
    """Run model evaluation step"""
    logger = logging.getLogger(__name__)
    logger.info("Starting model evaluation...")
    
    if evaluate_main is None:
        logger.error("Evaluation module not available")
        return False
    
    original_argv = sys.argv
    sys.argv = ['evaluate_model.py', '--model', model_path, '--data', test_data]
    
    try:
        evaluate_main()
        logger.info("Model evaluation completed successfully")
        return True
    except Exception as e:
        logger.error(f"Model evaluation failed: {e}")
        return False
    finally:
        sys.argv = original_argv

def main():
    """Main pipeline execution"""
    parser = argparse.ArgumentParser(description='Animal Detection Pipeline')
    parser.add_argument('--step', choices=['prepare', 'train', 'inference', 'evaluate', 'all'], 
                       default='all', help='Pipeline step to run')
    parser.add_argument('--model-type', choices=['pytorch', 'detectron2'], 
                       default='pytorch', help='Model type for training')
    parser.add_argument('--model-path', help='Path to trained model for inference/evaluation')
    parser.add_argument('--image-path', help='Path to image for inference')
    parser.add_argument('--test-data', help='Path to test data for evaluation')
    parser.add_argument('--dataset-path', default='KaggleDataset', help='Path to dataset for preparation')
    parser.add_argument('--output-path', default='prepared_dataset', help='Output path for prepared data')
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], 
                       default='INFO', help='Logging level')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logging(args.log_level)
    logger.info("Starting Animal Detection Pipeline")
    
    success = True
    
    if args.step in ['prepare', 'all']:
        success &= run_data_preparation(args.dataset_path, args.output_path)
    
    if success and args.step in ['train', 'all']:
        success &= run_training(args.model_type)
    
    if success and args.step in ['inference', 'all']:
        if not args.model_path or not args.image_path:
            logger.error("Model path and image path required for inference")
            success = False
        else:
            success &= run_inference(args.model_path, args.image_path)
    
    if success and args.step in ['evaluate', 'all']:
        if not args.model_path or not args.test_data:
            logger.error("Model path and test data path required for evaluation")
            success = False
        else:
            success &= run_evaluation(args.model_path, args.test_data)
    
    if success:
        logger.info("Pipeline completed successfully!")
    else:
        logger.error("Pipeline failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
