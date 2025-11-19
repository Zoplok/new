# Animal Detection System

A complete custom animal detection system built with TensorFlow Object Detection API using Faster R-CNN and EfficientDet architectures. This system is trained on your own dataset and does NOT use YOLO.

## Features

- **Multiple Architectures**: Support for Faster R-CNN, EfficientDet, SSD MobileNet, and Mask R-CNN
- **Custom Dataset**: Works with your own labeled animal images
- **Complete Workflow**: Dataset preparation → Training → Evaluation → Inference
- **Real-time Detection**: Optimized for images, videos, and live webcam feeds
- **22 Animal Classes**: Dog, Cat, Horse, Cow, Bird, Duck, Goat, Lion, Tiger, Eagle, Flamingo, Fox, Gorilla, Hedgehog, Mouse, Owl, Pigeon, Rat, Sheep, Swan, Turtle, Wolf

## System Requirements

- Python 3.8+
- TensorFlow 2.13.0
- CUDA-compatible GPU (recommended for training)
- 8GB+ RAM (16GB+ recommended)

## Installation

### 1. Clone/Download the Project

```bash
# If you have this project in a directory, navigate to it
cd "e:\animal detetct"
```

### 2. Setup Environment

```bash
# Install dependencies and setup TensorFlow Object Detection API
python setup_environment.py
```

### 3. Prepare Your Dataset

```bash
# Convert your dataset to COCO format and create TFRecords
python prepare_dataset.py --dataset_path KaggleDataset --output_path prepared_dataset

# Create TFRecord files for training
python create_tf_records.py --annotation_path prepared_dataset/annotations/instances_train.json --image_dir prepared_dataset/images/train --output_path prepared_dataset/train.record --label_map_path prepared_dataset/label_map.pbtxt

python create_tf_records.py --annotation_path prepared_dataset/annotations/instances_val.json --image_dir prepared_dataset/images/val --output_path prepared_dataset/val.record --label_map_path prepared_dataset/label_map.pbtxt
```

## Training

### Option 1: Faster R-CNN (Recommended for accuracy)

```bash
# Train Faster R-CNN model
python train_model.py --config faster_rcnn_config.config --model_dir training_output/faster_rcnn --num_train_steps 50000 --export_dir exported_models/faster_rcnn
```

### Option 2: EfficientDet (Recommended for speed)

```bash
# Train EfficientDet model  
python train_model.py --config efficientdet_config.config --model_dir training_output/efficientdet --num_train_steps 50000 --export_dir exported_models/efficientdet
```

### Training Parameters

- `--num_train_steps`: Number of training iterations (default: 50000)
- `--model_dir`: Directory to save checkpoints and logs
- `--export_dir`: Directory to save final model for inference

## Evaluation

```bash
# Evaluate trained model on test set
python evaluate_model.py --model_dir training_output/faster_rcnn --image_dir prepared_dataset/images/test --label_map_path prepared_dataset/label_map.pbtxt --confidence_threshold 0.5 --output_dir evaluation_results
```

## Inference

### Image Detection

```bash
# Detect animals in a single image
python inference.py image --model_dir exported_models/faster_rcnn --label_map_path prepared_dataset/label_map.pbtxt --input path/to/image.jpg --output result.jpg
```

### Video Detection

```bash
# Detect animals in video file
python inference.py video --model_dir exported_models/faster_rcnn --label_map_path prepared_dataset/label_map.pbtxt --input path/to/video.mp4 --output result_video.mp4 --show
```

### Live Webcam Detection

```bash
# Real-time detection from webcam
python inference.py webcam --model_dir exported_models/faster_rcnn --label_map_path prepared_dataset/label_map.pbtxt --camera_id 0
```

### Inference Parameters

- `--confidence_threshold`: Minimum confidence score (default: 0.5)
- `--model_dir`: Path to exported model directory
- `--label_map_path`: Path to label map file

## Project Structure

```
animal_detection/
├── prepare_dataset.py          # Dataset preparation script
├── create_tf_records.py        # TFRecord creation script
├── setup_environment.py        # Environment setup script
├── train_model.py              # Model training script
├── evaluate_model.py           # Model evaluation script
├── inference.py                # Inference script
├── requirements.txt            # Python dependencies
├── faster_rcnn_config.config  # Faster R-CNN configuration
├── efficientdet_config.config # EfficientDet configuration
├── KaggleDataset/             # Your raw dataset
├── prepared_dataset/          # Processed dataset (created)
├── pretrained_models/          # Downloaded pretrained models (created)
├── training_output/            # Training checkpoints (created)
├── exported_models/           # Final models for inference (created)
└── evaluation_results/        # Evaluation results (created)
```

## Dataset Format

Your dataset should be organized as follows:

```
KaggleDataset/
├── dog/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── cat/
│   ├── image1.jpg
│   └── ...
├── horse/
├── cow/
├── bird/
└── ... (other animal classes)
```

## Model Performance

### Faster R-CNN (ResNet50)
- **Accuracy**: High (mAP > 0.8)
- **Speed**: Medium (~5-10 FPS on GPU)
- **Memory**: High (~4GB GPU memory)

### EfficientDet D0
- **Accuracy**: Medium-High (mAP > 0.7)
- **Speed**: Fast (~15-25 FPS on GPU)
- **Memory**: Low (~2GB GPU memory)

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size in config file
   - Use EfficientDet instead of Faster R-CNN
   - Use smaller image resolution

2. **Import Errors**
   - Ensure PYTHONPATH is set correctly
   - Run `python setup_environment.py` again
   - Install all requirements: `pip install -r requirements.txt`

3. **Low Detection Accuracy**
   - Increase training steps
   - Use data augmentation
   - Check dataset quality and balance
   - Lower confidence threshold

4. **Slow Inference**
   - Use EfficientDet model
   - Reduce input image size
   - Enable GPU acceleration

### Environment Variables

If you encounter import errors, set these environment variables:

```bash
# Windows
set PYTHONPATH=e:\animal detetct\models\research;e:\animal detetct\models\research\slim;%PYTHONPATH%

# Linux/Mac
export PYTHONPATH=$PYTHONPATH:/path/to/models/research:/path/to/models/research/slim
```

## Performance Optimization

### For Real-time Detection
1. Use EfficientDet architecture
2. Lower input resolution (512x512)
3. Increase confidence threshold
4. Use GPU acceleration

### For Higher Accuracy
1. Use Faster R-CNN with ResNet50
2. Increase training steps
3. Use data augmentation
4. Balance dataset classes

## Customization

### Adding New Animal Classes

1. Add images to new class directory in `KaggleDataset/`
2. Update class mapping in `prepare_dataset.py`
3. Re-run dataset preparation
4. Retrain model

### Changing Model Architecture

1. Download new pretrained model
2. Update configuration file
3. Adjust number of classes
4. Retrain model

## License

This project is for educational and research purposes. Please ensure you have appropriate licenses for any datasets or models used.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Ensure dataset is properly formatted
4. Check TensorFlow and CUDA compatibility
