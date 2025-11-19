import os
import json
import torch
import numpy as np
from detectron2 import model_zoo
from detectron2.engine import DefaultTrainer, DefaultPredictor
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.structures import BoxMode
from detectron2.utils.visualizer import Visualizer
from detectron2.utils.visualizer import ColorMode
import cv2
import random

class AnimalDetectron2Trainer:
    def __init__(self, dataset_dir, output_dir, num_classes=22):
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        self.num_classes = num_classes
        
        # Animal classes
        self.classes = [
            'dog', 'cat', 'horse', 'cow', 'bird', 'duck', 'goat', 'lion', 'tiger',
            'eagle', 'flamingo', 'fox', 'gorilla', 'hedgehog', 'mouse', 'owl',
            'pigeon', 'rat', 'sheep', 'swan', 'turtle', 'wolf'
        ]
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Register datasets
        self.register_datasets()
        
        # Setup configuration
        self.setup_config()
    
    def get_animal_dicts(self, img_dir, json_file):
        """Load COCO format dataset"""
        with open(json_file, 'r') as f:
            coco_data = json.load(f)
        
        # Create image and annotation mappings
        image_map = {img['id']: img for img in coco_data['images']}
        category_map = {cat['id']: cat['name'] for cat in coco_data['categories']}
        
        dataset_dicts = []
        
        for annotation in coco_data['annotations']:
            image_info = image_map[annotation['image_id']]
            
            record = {}
            
            filename = os.path.join(img_dir, image_info['file_name'])
            height, width = cv2.imread(filename).shape[:2]
            
            record["file_name"] = filename
            record["image_id"] = annotation['image_id']
            record["height"] = height
            record["width"] = width
            
            # Convert COCO bbox to [x1, y1, x2, y2] format
            bbox = annotation['bbox']
            x1, y1, w, h = bbox
            x2 = x1 + w
            y2 = y1 + h
            
            obj = {
                "bbox": [x1, y1, x2, y2],
                "bbox_mode": BoxMode.XYXY_ABS,
                "category_id": category_map[annotation['category_id']] - 1,  # 0-indexed
                "iscrowd": 0
            }
            
            record["annotations"] = [obj]
            dataset_dicts.append(record)
        
        return dataset_dicts
    
    def register_datasets(self):
        """Register training and validation datasets"""
        # Training dataset
        train_json = os.path.join(self.dataset_dir, 'annotations', 'instances_train.json')
        train_img_dir = os.path.join(self.dataset_dir, 'images', 'train')
        
        DatasetCatalog.register("animal_train", lambda: self.get_animal_dicts(train_img_dir, train_json))
        MetadataCatalog.get("animal_train").set(thing_classes=self.classes)
        
        # Validation dataset
        val_json = os.path.join(self.dataset_dir, 'annotations', 'instances_val.json')
        val_img_dir = os.path.join(self.dataset_dir, 'images', 'val')
        
        DatasetCatalog.register("animal_val", lambda: self.get_animal_dicts(val_img_dir, val_json))
        MetadataCatalog.get("animal_val").set(thing_classes=self.classes)
    
    def setup_config(self):
        """Setup Detectron2 configuration"""
        self.cfg = get_cfg()
        
        # Use Faster R-CNN with ResNet-50 FPN
        self.cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
        self.cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
        
        # Dataset configuration
        self.cfg.DATASETS.TRAIN = ("animal_train",)
        self.cfg.DATASETS.TEST = ("animal_val",)
        self.cfg.DATALOADER.NUM_WORKERS = 2
        
        # Model configuration
        self.cfg.MODEL.ROI_HEADS.NUM_CLASSES = self.num_classes
        self.cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
        
        # Training configuration
        self.cfg.SOLVER.IMS_PER_BATCH = 2
        self.cfg.SOLVER.BASE_LR = 0.00025
        self.cfg.SOLVER.MAX_ITER = 10000
        self.cfg.SOLVER.STEPS = []
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        
        # Output directory
        self.cfg.OUTPUT_DIR = self.output_dir
    
    def train(self):
        """Train the model"""
        print("Starting training...")
        
        trainer = DefaultTrainer(self.cfg)
        trainer.resume_or_load(resume=False)
        trainer.train()
        
        print(f"Training completed! Model saved to {self.output_dir}")
        
        # Save final model
        final_model_path = os.path.join(self.output_dir, "model_final.pth")
        print(f"Final model: {final_model_path}")
        
        return final_model_path

class AnimalDetectron2Inference:
    def __init__(self, model_path, config_path, classes):
        self.model_path = model_path
        self.config_path = config_path
        self.classes = classes
        
        # Setup configuration
        self.cfg = get_cfg()
        self.cfg.merge_from_file(config_path)
        self.cfg.MODEL.WEIGHTS = model_path
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        
        # Create predictor
        self.predictor = DefaultPredictor(self.cfg)
    
    def detect_animals(self, image_path, confidence_threshold=0.5):
        """Detect animals in an image"""
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image {image_path}")
            return None, None
        
        # Run inference
        outputs = self.predictor(image)
        
        # Filter by confidence
        instances = outputs["instances"].to("cpu")
        scores = instances.scores.numpy()
        boxes = instances.pred_boxes.tensor.numpy()
        classes = instances.pred_classes.numpy()
        
        # Apply confidence threshold
        valid_indices = scores >= confidence_threshold
        
        filtered_results = {
            'boxes': boxes[valid_indices],
            'scores': scores[valid_indices],
            'classes': classes[valid_indices]
        }
        
        return image, filtered_results
    
    def visualize_detections(self, image, results, output_path=None):
        """Visualize detection results"""
        if results is None:
            return None
        
        # Create visualization
        v = Visualizer(
            image[:, :, ::-1],
            metadata=MetadataCatalog.get("animal_val"),
            scale=0.5,
            instance_mode=ColorMode.IMAGE_BW
        )
        
        # Create Detectron2 instances format
        from detectron2.structures import Instances, Boxes
        
        instances = Instances(image.shape[:2])
        instances.pred_boxes = Boxes(torch.tensor(results['boxes']))
        instances.scores = torch.tensor(results['scores'])
        instances.pred_classes = torch.tensor(results['classes'])
        
        out = v.draw_instance_predictions(instances)
        result_image = out.get_image()
        
        # Convert back to BGR
        result_image_bgr = result_image[:, :, ::-1]
        
        # Save if output path provided
        if output_path:
            cv2.imwrite(output_path, result_image_bgr)
            print(f"Result saved to {output_path}")
        
        return result_image_bgr
    
    def process_video(self, video_path, output_path=None, show_live=False):
        """Process video file"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        total_detections = 0
        
        print(f"Processing video: {video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect animals
            image, results = self.detect_animals_frame(frame)
            
            if results:
                num_detections = len(results['scores'])
                total_detections += num_detections
                
                # Visualize
                frame_with_detections = self.visualize_detections_frame(frame, results)
                
                # Write frame
                if writer:
                    writer.write(frame_with_detections)
                
                # Show live
                if show_live:
                    cv2.imshow('Animal Detection', frame_with_detections)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames...")
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        
        print(f"Video processing completed!")
        print(f"Total frames: {frame_count}")
        print(f"Total detections: {total_detections}")
    
    def detect_animals_frame(self, frame):
        """Detect animals in a video frame"""
        # Run inference
        outputs = self.predictor(frame)
        
        # Filter by confidence
        instances = outputs["instances"].to("cpu")
        scores = instances.scores.numpy()
        boxes = instances.pred_boxes.tensor.numpy()
        classes = instances.pred_classes.numpy()
        
        # Apply confidence threshold
        valid_indices = scores >= 0.5
        
        if len(valid_indices) > 0:
            filtered_results = {
                'boxes': boxes[valid_indices],
                'scores': scores[valid_indices],
                'classes': classes[valid_indices]
            }
            return frame, filtered_results
        
        return frame, None
    
    def visualize_detections_frame(self, frame, results):
        """Visualize detections in a video frame"""
        if results is None:
            return frame
        
        # Draw bounding boxes and labels
        for i in range(len(results['scores'])):
            box = results['boxes'][i]
            score = results['scores'][i]
            class_id = results['classes'][i]
            class_name = self.classes[class_id]
            
            x1, y1, x2, y2 = map(int, box)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {score:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return frame

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Detectron2 Animal Detection')
    parser.add_argument('--mode', type=str, choices=['train', 'inference'], required=True)
    parser.add_argument('--dataset_dir', type=str, help='Dataset directory')
    parser.add_argument('--output_dir', type=str, default='detectron2_output', help='Output directory')
    parser.add_argument('--model_path', type=str, help='Path to trained model')
    parser.add_argument('--config_path', type=str, help='Path to config file')
    parser.add_argument('--input', type=str, help='Input image/video path')
    parser.add_argument('--output', type=str, help='Output path')
    
    args = parser.parse_args()
    
    classes = [
        'dog', 'cat', 'horse', 'cow', 'bird', 'duck', 'goat', 'lion', 'tiger',
        'eagle', 'flamingo', 'fox', 'gorilla', 'hedgehog', 'mouse', 'owl',
        'pigeon', 'rat', 'sheep', 'swan', 'turtle', 'wolf'
    ]
    
    if args.mode == 'train':
        if not args.dataset_dir:
            print("Error: --dataset_dir required for training")
            return
        
        trainer = AnimalDetectron2Trainer(args.dataset_dir, args.output_dir)
        model_path = trainer.train()
        print(f"Training completed! Model saved to: {model_path}")
        
    elif args.mode == 'inference':
        if not args.model_path or not args.config_path or not args.input:
            print("Error: --model_path, --config_path, and --input required for inference")
            return
        
        detector = AnimalDetectron2Inference(args.model_path, args.config_path, classes)
        
        # Check if input is image or video
        if args.input.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            image, results = detector.detect_animals(args.input)
            if results:
                detector.visualize_detections(image, results, args.output)
        else:
            detector.process_video(args.input, args.output, show_live=True)

if __name__ == "__main__":
    main()
