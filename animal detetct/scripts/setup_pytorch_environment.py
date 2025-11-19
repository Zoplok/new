import os
import subprocess
import sys

def setup_pytorch_environment():
    """Setup PyTorch and Detectron2 environment"""
    print("Setting up PyTorch and Detectron2 environment...")
    
    # Install PyTorch dependencies
    print("Installing PyTorch and dependencies...")
    subprocess.run([
        sys.executable, "-m", "pip", "install", "-r", "requirements_pytorch.txt"
    ], check=True)
    
    print("PyTorch environment setup completed!")

def main():
    setup_pytorch_environment()

if __name__ == "__main__":
    main()
