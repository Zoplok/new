import os
import subprocess
import sys
import urllib.request
import zipfile
import shutil

def setup_tensorflow_object_detection():
    """Setup TensorFlow Object Detection API"""
    print("Setting up TensorFlow Object Detection API...")
    
    # Create models directory
    models_dir = "models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    
    # Clone TensorFlow models repository
    if not os.path.exists(os.path.join(models_dir, "research")):
        print("Cloning TensorFlow models repository...")
        subprocess.run([
            "git", "clone", 
            "https://github.com/tensorflow/models.git",
            os.path.join(models_dir, "research")
        ], check=True)
    
    # Compile protobufs
    research_dir = os.path.join(models_dir, "research")
    slim_dir = os.path.join(research_dir, "slim")
    
    print("Compiling protobufs...")
    subprocess.run([
        "protoc", 
        os.path.join(research_dir, "object_detection", "protos", "*.proto"),
        "--python_out=."
    ], cwd=research_dir, check=True)
    
    # Install Object Detection API
    print("Installing Object Detection API...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", 
        "-e", research_dir
    ], check=True)
    
    # Install COCO API
    print("Installing COCO API...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "pycocotools"
    ], check=True)
    
    # Add to PYTHONPATH
    current_path = os.environ.get('PYTHONPATH', '')
    new_paths = [research_dir, slim_dir]
    
    for path in new_paths:
        if path not in current_path:
            current_path = os.pathsep.join([current_path, path])
    
    print(f"Add these paths to your PYTHONPATH: {os.pathsep.join(new_paths)}")
    print("Or run: export PYTHONPATH=$PYTHONPATH:" + os.pathsep.join(new_paths))

def download_pretrained_models():
    """Download pretrained models"""
    print("Downloading pretrained models...")
    
    models_dir = "pretrained_models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
    
    # Faster R-CNN ResNet50 V1 640x640
    model_url = "http://download.tensorflow.org/models/object_detection/tf2/20200711/faster_rcnn_resnet50_v1_640x640_coco17_tpu-8.tar.gz"
    model_name = "faster_rcnn_resnet50_v1_640x640_coco17_tpu-8"
    
    model_path = os.path.join(models_dir, f"{model_name}.tar.gz")
    extract_path = os.path.join(models_dir, model_name)
    
    if not os.path.exists(extract_path):
        print(f"Downloading {model_name}...")
        urllib.request.urlretrieve(model_url, model_path)
        
        print(f"Extracting {model_name}...")
        with zipfile.ZipFile(model_path, 'r') if model_path.endswith('.zip') else tarfile.open(model_path, 'r:gz') as tar_ref:
            tar_ref.extractall(models_dir)
        
        os.remove(model_path)
        print(f"Model extracted to {extract_path}")
    else:
        print(f"Model already exists at {extract_path}")
    
    # EfficientDet D0 512x512
    efficientdet_url = "http://download.tensorflow.org/models/object_detection/tf2/20200711/efficientdet_d0_coco17_tpu-32.tar.gz"
    efficientdet_name = "efficientdet_d0_coco17_tpu-32"
    
    efficientdet_path = os.path.join(models_dir, f"{efficientdet_name}.tar.gz")
    efficientdet_extract_path = os.path.join(models_dir, efficientdet_name)
    
    if not os.path.exists(efficientdet_extract_path):
        print(f"Downloading {efficientdet_name}...")
        urllib.request.urlretrieve(efficientdet_url, efficientdet_path)
        
        print(f"Extracting {efficientdet_name}...")
        import tarfile
        with tarfile.open(efficientdet_path, 'r:gz') as tar_ref:
            tar_ref.extractall(models_dir)
        
        os.remove(efficientdet_path)
        print(f"Model extracted to {efficientdet_extract_path}")
    else:
        print(f"Model already exists at {efficientdet_extract_path}")

def main():
    """Main setup function"""
    print("Starting environment setup...")
    
    # Install Python dependencies
    print("Installing Python dependencies...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
    ], check=True)
    
    # Setup TensorFlow Object Detection API
    setup_tensorflow_object_detection()
    
    # Download pretrained models
    download_pretrained_models()
    
    print("Environment setup completed!")
    print("\nNext steps:")
    print("1. Prepare your dataset using: python prepare_dataset.py --dataset_path KaggleDataset --output_path prepared_dataset")
    print("2. Train the model using: python train_model.py")
    print("3. Run inference using: python inference.py")

if __name__ == "__main__":
    import tarfile
    main()
