import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.transforms import functional as F
import cv2
import numpy as np
from PIL import Image
import random
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

class AnimalDataset(Dataset):
    def __init__(self, img_dir, annotation_file, transforms=None):
        self.img_dir = img_dir
        self.transforms = transforms
        
        # Load COCO annotations
        with open(annotation_file, 'r') as f:
            self.coco_data = json.load(f)
        
        # Create mappings
        self.image_map = {img['id']: img for img in self.coco_data['images']}
        self.category_map = {cat['id']: cat for cat in self.coco_data['categories']}
        
        # Group annotations by image
        self.annotations_by_image = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.annotations_by_image:
                self.annotations_by_image[img_id] = []
            self.annotations_by_image[img_id].append(ann)
        
        # Get list of image IDs
        self.image_ids = list(self.annotations_by_image.keys())
        
        # Create category to index mapping
        self.category_to_idx = {cat['name']: i for i, cat in enumerate(self.coco_data['categories'])}
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_info = self.image_map[img_id]
        
        # Load image
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        image = Image.open(img_path).convert("RGB")
        
        # Get annotations for this image
        annotations = self.annotations_by_image[img_id]
        
        # Convert annotations
        boxes = []
        labels = []
        
        for ann in annotations:
            bbox = ann['bbox']  # COCO format: [x, y, width, height]
            x, y, w, h = bbox
            
            # Convert to [x1, y1, x2, y2] format
            boxes.append([x, y, x + w, y + h])
            labels.append(self.category_to_idx[self.category_map[ann['category_id']]['name']])
        
        # Convert to tensors
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        # Create target dictionary
        target = {
            'boxes': boxes,
            'labels': labels,
            'image_id': torch.tensor([img_id])
        }
        
        # Apply transforms if specified
        if self.transforms:
            image = self.transforms(image)
        else:
            image = F.to_tensor(image)
        
        return image, target

class AnimalDetectionTrainer:
    def __init__(self, dataset_dir, num_classes=22):
        self.dataset_dir = dataset_dir
        self.num_classes = num_classes
        
        # Animal classes
        self.classes = [
            'dog', 'cat', 'horse', 'cow', 'bird', 'duck', 'goat', 'lion', 'tiger',
            'eagle', 'flamingo', 'fox', 'gorilla', 'hedgehog', 'mouse', 'owl',
            'pigeon', 'rat', 'sheep', 'swan', 'turtle', 'wolf'
        ]
        
        # Setup model
        self.setup_model()
        
        # Setup datasets
        self.setup_datasets()
    
    def setup_model(self):
        """Setup Faster R-CNN model"""
        # Load pretrained Faster R-CNN model
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT')
        
        # Replace the classifier with a new one for our number of classes
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, self.num_classes
        )
        
        # Move model to device
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.model.to(self.device)
        
        # Setup optimizer
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
        
        # Setup learning rate scheduler
        self.lr_scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=3, gamma=0.1)
    
    def setup_datasets(self):
        """Setup training and validation datasets"""
        # Training dataset
        train_json = os.path.join(self.dataset_dir, 'annotations', 'instances_train.json')
        train_img_dir = os.path.join(self.dataset_dir, 'images', 'train')
        
        self.train_dataset = AnimalDataset(train_img_dir, train_json)
        
        # Validation dataset
        val_json = os.path.join(self.dataset_dir, 'annotations', 'instances_val.json')
        val_img_dir = os.path.join(self.dataset_dir, 'images', 'val')
        
        self.val_dataset = AnimalDataset(val_img_dir, val_json)
        
        # Setup data loaders
        self.train_loader = DataLoader(
            self.train_dataset, 
            batch_size=2, 
            shuffle=True, 
            num_workers=0,  # Windows compatibility
            collate_fn=self.collate_fn
        )
        
        self.val_loader = DataLoader(
            self.val_dataset, 
            batch_size=2, 
            shuffle=False, 
            num_workers=0,  # Windows compatibility
            collate_fn=self.collate_fn
        )
    
    def collate_fn(self, batch):
        return tuple(zip(*batch))
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        
        total_loss = 0
        num_batches = 0
        
        for images, targets in self.train_loader:
            images = list(image.to(self.device) for image in images)
            targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
            
            # Forward pass
            loss_dict = self.model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            # Backward pass
            self.optimizer.zero_grad()
            losses.backward()
            self.optimizer.step()
            
            total_loss += losses.item()
            num_batches += 1
            
            print(f"Batch loss: {losses.item():.4f}")
        
        return total_loss / num_batches
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        
        val_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for images, targets in self.val_loader:
                images = list(image.to(self.device) for image in images)
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]
                
                # Forward pass
                loss_dict = self.model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                
                val_loss += losses.item()
                num_batches += 1
        
        return val_loss / num_batches
    
    def train(self, num_epochs=10):
        """Train the model"""
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Training samples: {len(self.train_dataset)}")
        print(f"Validation samples: {len(self.val_dataset)}")
        
        train_losses = []
        val_losses = []
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss = self.train_epoch()
            train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate()
            val_losses.append(val_loss)
            
            # Update learning rate
            self.lr_scheduler.step()
            
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
        
        # Save model
        model_path = "animal_detection_model.pth"
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'classes': self.classes,
            'num_classes': self.num_classes
        }, model_path)
        
        print(f"\nTraining completed! Model saved to {model_path}")
        
        # Plot training curves
        self.plot_training_curves(train_losses, val_losses)
        
        return model_path
    
    def plot_training_curves(self, train_losses, val_losses):
        """Plot training and validation losses"""
        plt.figure(figsize=(10, 5))
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig('training_curves.png')
        plt.close()
        print("Training curves saved to training_curves.png")

class AnimalDetector:
    def __init__(self, model_path):
        """Initialize detector with trained model"""
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Setup model
        self.classes = checkpoint['classes']
        self.num_classes = checkpoint['num_classes']
        
        # Create model
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights='DEFAULT')
        
        # Replace the classifier with a new one for our number of classes
        in_features = self.model.roi_heads.box_predictor.cls_score.in_features
        self.model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, self.num_classes
        )
        
        # Load state dict
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Move to device
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.model.to(self.device)
    
    def detect(self, image_path, confidence_threshold=0.5):
        """Detect animals in an image"""
        # Load image
        image = Image.open(image_path).convert("RGB")
        image_tensor = F.to_tensor(image).to(self.device)
        
        # Run inference
        with torch.no_grad():
            predictions = self.model([image_tensor])
        
        # Process predictions
        pred = predictions[0]
        scores = pred['scores'].cpu().numpy()
        boxes = pred['boxes'].cpu().numpy()
        labels = pred['labels'].cpu().numpy()
        
        # Filter by confidence
        valid_indices = scores >= confidence_threshold
        
        results = {
            'boxes': boxes[valid_indices],
            'scores': scores[valid_indices],
            'labels': labels[valid_indices],
            'classes': [self.classes[label] for label in labels[valid_indices]]
        }
        
        return image, results
    
    def visualize_detections(self, image, results, output_path=None):
        """Visualize detection results"""
        if results is None or len(results['scores']) == 0:
            return None
        
        # Convert PIL to OpenCV format
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Draw bounding boxes
        for i in range(len(results['scores'])):
            box = results['boxes'][i]
            score = results['scores'][i]
            class_name = results['classes'][i]
            
            x1, y1, x2, y2 = map(int, box)
            
            # Draw bounding box
            cv2.rectangle(image_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {score:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(image_cv, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(image_cv, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        # Save if output path provided
        if output_path:
            cv2.imwrite(output_path, image_cv)
            print(f"Result saved to {output_path}")
        
        return image_cv
    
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
            
            # Convert frame to PIL
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_pil = Image.fromarray(frame_rgb)
            
            # Detect animals
            image, results = self.detect_frame(frame_pil)
            
            if results and len(results['scores']) > 0:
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
            else:
                if writer:
                    writer.write(frame)
            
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
    
    def detect_frame(self, frame_pil):
        """Detect animals in a frame"""
        image_tensor = F.to_tensor(frame_pil).to(self.device)
        
        # Run inference
        with torch.no_grad():
            predictions = self.model([image_tensor])
        
        # Process predictions
        pred = predictions[0]
        scores = pred['scores'].cpu().numpy()
        boxes = pred['boxes'].cpu().numpy()
        labels = pred['labels'].cpu().numpy()
        
        # Filter by confidence
        valid_indices = scores >= 0.5
        
        if len(valid_indices) > 0:
            results = {
                'boxes': boxes[valid_indices],
                'scores': scores[valid_indices],
                'labels': labels[valid_indices],
                'classes': [self.classes[label] for label in labels[valid_indices]]
            }
            return frame_pil, results
        
        return frame_pil, None
    
    def visualize_detections_frame(self, frame, results):
        """Visualize detections in a frame"""
        if results is None or len(results['scores']) == 0:
            return frame
        
        # Draw bounding boxes and labels
        for i in range(len(results['scores'])):
            box = results['boxes'][i]
            score = results['scores'][i]
            class_name = results['classes'][i]
            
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
    
    parser = argparse.ArgumentParser(description='PyTorch Animal Detection')
    parser.add_argument('--mode', type=str, choices=['train', 'inference'], required=True)
    parser.add_argument('--dataset_dir', type=str, help='Dataset directory')
    parser.add_argument('--model_path', type=str, help='Path to trained model')
    parser.add_argument('--input', type=str, help='Input image/video path')
    parser.add_argument('--output', type=str, help='Output path')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        if not args.dataset_dir:
            print("Error: --dataset_dir required for training")
            return
        
        trainer = AnimalDetectionTrainer(args.dataset_dir)
        model_path = trainer.train(num_epochs=args.epochs)
        print(f"Training completed! Model saved to: {model_path}")
        
    elif args.mode == 'inference':
        if not args.model_path or not args.input:
            print("Error: --model_path and --input required for inference")
            return
        
        detector = AnimalDetector(args.model_path)
        
        # Check if input is image or video
        if args.input.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            image, results = detector.detect(args.input)
            if results:
                detector.visualize_detections(image, results, args.output)
                print(f"Detected {len(results['scores'])} animals")
                for i, (class_name, score) in enumerate(zip(results['classes'], results['scores'])):
                    print(f"  {i+1}. {class_name}: {score:.2f}")
        else:
            detector.process_video(args.input, args.output, show_live=True)

if __name__ == "__main__":
    main()
