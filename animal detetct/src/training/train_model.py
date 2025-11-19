import os
import sys
import subprocess
import argparse
import tensorflow as tf

def setup_environment():
    """Setup environment variables for TensorFlow Object Detection API"""
    models_dir = os.path.join(os.getcwd(), "models", "research")
    slim_dir = os.path.join(models_dir, "slim")
    
    current_path = os.environ.get('PYTHONPATH', '')
    new_paths = [models_dir, slim_dir]
    
    for path in new_paths:
        if path not in current_path:
            os.environ['PYTHONPATH'] = os.pathsep.join([current_path, path])
            current_path = os.environ['PYTHONPATH']

def train_model(config_file, model_dir, num_train_steps=50000, num_eval_steps=2000):
    """Train the object detection model"""
    
    print("Starting model training...")
    
    # Setup environment
    setup_environment()
    
    # Create model directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    # Training command
    train_cmd = [
        sys.executable,
        os.path.join("models", "research", "object_detection", "model_main_tf2.py"),
        "--model_dir", model_dir,
        "--pipeline_config_path", config_file,
        "--num_train_steps", str(num_train_steps),
        "--alsologtostderr"
    ]
    
    print(f"Training command: {' '.join(train_cmd)}")
    
    # Start training
    try:
        subprocess.run(train_cmd, check=True)
        print("Training completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Training failed with error: {e}")
        return False
    
    return True

def export_model(model_dir, output_directory, checkpoint_step=None):
    """Export trained model for inference"""
    
    print("Exporting model...")
    
    setup_environment()
    
    # Find latest checkpoint if not specified
    if checkpoint_step is None:
        checkpoint_dir = os.path.join(model_dir, "checkpoint")
        if os.path.exists(checkpoint_dir):
            with open(checkpoint_dir, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if "model_checkpoint_path:" in line:
                        checkpoint_path = line.split('"')[1]
                        checkpoint_step = checkpoint_path.split('-')[-1]
                        break
    
    if checkpoint_step is None:
        print("Could not find checkpoint step")
        return False
    
    # Export command
    export_cmd = [
        sys.executable,
        os.path.join("models", "research", "object_detection", "exporter_main_v2.py"),
        "--input_type", "image_tensor",
        "--pipeline_config_path", os.path.join(model_dir, "pipeline.config"),
        "--trained_checkpoint_dir", model_dir,
        "--output_directory", output_directory
    ]
    
    print(f"Export command: {' '.join(export_cmd)}")
    
    try:
        subprocess.run(export_cmd, check=True)
        print(f"Model exported to: {output_directory}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Export failed with error: {e}")
        return False

def evaluate_model(config_file, model_dir, checkpoint_dir=None):
    """Evaluate the trained model"""
    
    print("Starting model evaluation...")
    
    setup_environment()
    
    # Evaluation command
    eval_cmd = [
        sys.executable,
        os.path.join("models", "research", "object_detection", "model_main_tf2.py"),
        "--model_dir", model_dir,
        "--pipeline_config_path", config_file,
        "--checkpoint_dir", checkpoint_dir if checkpoint_dir else model_dir,
        "--run_once", "True",
        "--alsologtostderr"
    ]
    
    print(f"Evaluation command: {' '.join(eval_cmd)}")
    
    try:
        subprocess.run(eval_cmd, check=True)
        print("Evaluation completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"Evaluation failed with error: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description='Train animal detection model')
    parser.add_argument('--config', type=str, required=True, help='Path to pipeline config file')
    parser.add_argument('--model_dir', type=str, required=True, help='Directory to save trained model')
    parser.add_argument('--num_train_steps', type=int, default=50000, help='Number of training steps')
    parser.add_argument('--num_eval_steps', type=int, default=2000, help='Number of evaluation steps')
    parser.add_argument('--export_dir', type=str, help='Directory to export trained model')
    parser.add_argument('--eval_only', action='store_true', help='Only run evaluation')
    parser.add_argument('--export_only', action='store_true', help='Only export model')
    
    args = parser.parse_args()
    
    if args.eval_only:
        success = evaluate_model(args.config, args.model_dir)
    elif args.export_only:
        if not args.export_dir:
            print("Error: --export_dir required when using --export_only")
            return
        success = export_model(args.model_dir, args.export_dir)
    else:
        # Train model
        success = train_model(
            args.config, 
            args.model_dir, 
            args.num_train_steps, 
            args.num_eval_steps
        )
        
        if success and args.export_dir:
            # Export model
            export_model(args.model_dir, args.export_dir)
            
            # Evaluate model
            evaluate_model(args.config, args.model_dir)
    
    if success:
        print("Process completed successfully!")
    else:
        print("Process failed!")

if __name__ == "__main__":
    main()
