import os
import sys
import subprocess
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from object_detection.utils import label_map_util
from object_detection.utils import visualization_utils as viz_utils
from object_detection.builders import model_builder
from object_detection.utils import config_util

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

def load_model(model_dir):
    """Load trained model for evaluation"""
    print(f"Loading model from {model_dir}...")
    
    # Load pipeline config
    pipeline_config = os.path.join(model_dir, 'pipeline.config')
    configs = config_util.get_configs_from_pipeline_file(pipeline_config)
    model_config = configs['model']
    detection_model = model_builder.build(model_config, is_training=False)
    
    # Restore checkpoint
    ckpt = tf.compat.v2.train.Checkpoint(model=detection_model)
    ckpt.restore(os.path.join(model_dir, 'checkpoint', 'ckpt-0')).expect_partial()
    
    return detection_model

def evaluate_on_images(model, image_dir, label_map_path, confidence_threshold=0.5):
    """Evaluate model on a directory of images"""
    
    # Load label map
    category_index = label_map_util.create_category_index_from_labelmap(label_map_path, use_display_name=True)
    
    # Get image files
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    results = []
    
    for image_file in image_files:
        image_path = os.path.join(image_dir, image_file)
        
        # Load image
        image_np = tf.io.decode_image(tf.io.read_file(image_path))
        image_np = image_np.numpy()
        
        # Convert to uint8 if needed
        if image_np.dtype != np.uint8:
            image_np = (image_np * 255).astype(np.uint8)
        
        # Add batch dimension
        input_tensor = tf.convert_to_tensor(image_np)
        input_tensor = input_tensor[tf.newaxis, ...]
        
        # Run inference
        detections = model(input_tensor)
        
        # All outputs are batches, so remove batch dimension
        num_detections = int(detections.pop('num_detections'))
        detections = {key: value[0, :num_detections].numpy() for key, value in detections.items()}
        detections['num_detections'] = num_detections
        detections['detection_classes'] = detections['detection_classes'].astype(np.int64)
        
        # Filter by confidence
        valid_detections = detections['detection_scores'] >= confidence_threshold
        num_valid = np.sum(valid_detections)
        
        # Store results
        result = {
            'image': image_file,
            'num_detections': num_valid,
            'detection_scores': detections['detection_scores'][valid_detections].tolist(),
            'detection_classes': detections['detection_classes'][valid_detections].tolist(),
            'detection_boxes': detections['detection_boxes'][valid_detections].tolist()
        }
        results.append(result)
        
        print(f"Processed {image_file}: {num_valid} detections")
    
    return results

def calculate_metrics(results, label_map_path):
    """Calculate evaluation metrics"""
    
    # Load label map
    category_index = label_map_util.create_category_index_from_labelmap(label_map_path, use_display_name=True)
    
    # Calculate per-class statistics
    class_counts = {}
    class_confidences = {}
    
    for result in results:
        for i, class_id in enumerate(result['detection_classes']):
            class_name = category_index.get(class_id, {'name': 'unknown'})['name']
            
            if class_name not in class_counts:
                class_counts[class_name] = 0
                class_confidences[class_name] = []
            
            class_counts[class_name] += 1
            class_confidences[class_name].append(result['detection_scores'][i])
    
    # Calculate average confidences
    avg_confidences = {}
    for class_name, confidences in class_confidences.items():
        avg_confidences[class_name] = np.mean(confidences)
    
    # Overall statistics
    total_detections = sum(len(result['detection_classes']) for result in results)
    total_images = len(results)
    avg_detections_per_image = total_detections / total_images if total_images > 0 else 0
    
    metrics = {
        'total_images': total_images,
        'total_detections': total_detections,
        'avg_detections_per_image': avg_detections_per_image,
        'class_counts': class_counts,
        'avg_confidences': avg_confidences
    }
    
    return metrics

def plot_results(results, output_dir):
    """Plot evaluation results"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Detection counts per image
    detection_counts = [len(result['detection_classes']) for result in results]
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.hist(detection_counts, bins=20, alpha=0.7)
    plt.xlabel('Number of Detections per Image')
    plt.ylabel('Frequency')
    plt.title('Detection Distribution')
    plt.grid(True, alpha=0.3)
    
    # Confidence scores
    all_confidences = []
    for result in results:
        all_confidences.extend(result['detection_scores'])
    
    plt.subplot(1, 2, 2)
    plt.hist(all_confidences, bins=20, alpha=0.7)
    plt.xlabel('Confidence Score')
    plt.ylabel('Frequency')
    plt.title('Confidence Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'evaluation_plots.png'), dpi=150)
    plt.close()
    
    print(f"Plots saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Evaluate animal detection model')
    parser.add_argument('--model_dir', type=str, required=True, help='Path to trained model directory')
    parser.add_argument('--image_dir', type=str, required=True, help='Path to test images directory')
    parser.add_argument('--label_map_path', type=str, required=True, help='Path to label map file')
    parser.add_argument('--confidence_threshold', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--output_dir', type=str, default='evaluation_results', help='Output directory for results')
    
    args = parser.parse_args()
    
    # Setup environment
    setup_environment()
    
    # Load model
    model = load_model(args.model_dir)
    
    # Evaluate on images
    print("Evaluating model on test images...")
    results = evaluate_on_images(model, args.image_dir, args.label_map_path, args.confidence_threshold)
    
    # Calculate metrics
    metrics = calculate_metrics(results, args.label_map_path)
    
    # Print results
    print("\n=== Evaluation Results ===")
    print(f"Total images processed: {metrics['total_images']}")
    print(f"Total detections: {metrics['total_detections']}")
    print(f"Average detections per image: {metrics['avg_detections_per_image']:.2f}")
    
    print("\n=== Detection Counts by Class ===")
    for class_name, count in sorted(metrics['class_counts'].items()):
        avg_conf = metrics['avg_confidences'].get(class_name, 0)
        print(f"{class_name}: {count} detections (avg confidence: {avg_conf:.3f})")
    
    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save metrics
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save detailed results
    with open(os.path.join(args.output_dir, 'detailed_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot results
    plot_results(results, args.output_dir)
    
    print(f"\nResults saved to {args.output_dir}")

if __name__ == "__main__":
    main()
