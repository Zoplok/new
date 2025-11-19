# Animal Detection Pipeline

## Project Structure

```
animal detetct/
├── main.py                 # Main entry point - runs the entire pipeline
├── src/                    # Source code modules
│   ├── data/              # Data preparation modules
│   │   ├── __init__.py
│   │   ├── prepare_dataset.py
│   │   └── create_tf_records.py
│   ├── training/          # Model training modules
│   │   ├── __init__.py
│   │   ├── train_pytorch_rcnn.py
│   │   ├── train_detectron2.py
│   │   └── train_model.py
│   ├── inference/         # Model inference modules
│   │   ├── __init__.py
│   │   └── inference.py
│   └── evaluation/        # Model evaluation modules
│       ├── __init__.py
│       └── evaluate_model.py
├── configs/               # Configuration files
│   ├── efficientdet_config.config
│   └── faster_rcnn_config.config
├── scripts/               # Utility scripts
│   ├── run_pytorch_pipeline.py
│   ├── run_simple_pipeline.py
│   ├── run_training_pipeline.py
│   ├── setup_environment.py
│   └── setup_pytorch_environment.py
├── logs/                  # Log files
├── outputs/               # Model outputs and results
├── KaggleDataset/         # Raw dataset
├── prepared_dataset/      # Processed dataset
└── requirements*.txt      # Dependencies
```

## Usage

### Run Complete Pipeline
```bash
python main.py --step all
```

### Run Individual Steps

1. **Data Preparation**:
```bash
python main.py --step prepare --dataset-path KaggleDataset --output-path prepared_dataset
```

2. **Model Training** (PyTorch):
```bash
python main.py --step train --model-type pytorch
```

3. **Model Training** (Detectron2):
```bash
python main.py --step train --model-type detectron2
```

4. **Inference**:
```bash
python main.py --step inference --model-path path/to/model.pth --image-path path/to/image.jpg
```

5. **Evaluation**:
```bash
python main.py --step evaluate --model-path path/to/model.pth --test-data path/to/test/data
```

### Command Line Options

- `--step`: Choose which step to run (`prepare`, `train`, `inference`, `evaluate`, `all`)
- `--model-type`: Model type for training (`pytorch`, `detectron2`)
- `--model-path`: Path to trained model (required for inference/evaluation)
- `--image-path`: Path to image for inference
- `--test-data`: Path to test data for evaluation
- `--dataset-path`: Path to dataset for preparation (default: KaggleDataset)
- `--output-path`: Output path for prepared data (default: prepared_dataset)
- `--log-level`: Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`)

## Dependencies

Install required packages based on your needs:

- For PyTorch pipeline: `pip install -r requirements_pytorch.txt`
- For TensorFlow pipeline: `pip install -r requirements.txt`
- For simple setup: `pip install -r requirements_simple.txt`

## Notes

- The pipeline gracefully handles missing dependencies and will warn you if modules are unavailable
- Logs are saved to `logs/pipeline.log`
- The main.py file orchestrates all pipeline steps with proper error handling
- Each module can still be run individually if needed

## Examples

### Quick Start (Data Prep Only)
```bash
python main.py --step prepare
```

### Full Pipeline with PyTorch
```bash
python main.py --step all --model-type pytorch
```

### Run Inference on Trained Model
```bash
python main.py --step inference --model-path outputs/pytorch_model.pth --image-path test_image.jpg
```
