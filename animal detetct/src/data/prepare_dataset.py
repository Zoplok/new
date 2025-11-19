import os
import json
import random
import cv2
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import argparse

class DatasetPreparator:
    def __init__(self, dataset_path, output_path, train_split=0.8, val_split=0.1, test_split=0.1):
        self.dataset_path = dataset_path
        self.output_path = output_path
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        
        # Create output directories
        os.makedirs(os.path.join(output_path, 'images', 'train'), exist_ok=True)
        os.makedirs(os.path.join(output_path, 'images', 'val'), exist_ok=True)
        os.makedirs(os.path.join(output_path, 'images', 'test'), exist_ok=True)
        os.makedirs(os.path.join(output_path, 'annotations'), exist_ok=True)
        
        # Animal classes mapping
        self.classes = {
            'dog': 1,
            'cat': 2, 
            'horse': 3,
            'cow': 4,
            'bird': 5,
            'duck': 6,
            'goat': 7,
            'lion': 8,
            'tiger': 9,
            'eagle': 10,
            'flamingo': 11,
            'fox': 12,
            'gorilla': 13,
            'hedgehog': 14,
            'mouse': 15,
            'owl': 16,
            'pigeon': 17,
            'rat': 18,
            'sheep': 19,
            'swan': 20,
            'turtle': 21,
            'wolf': 22
        }
        
    def get_image_files(self, class_path):
        """Get all image files from a class directory"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        files = []
        for file in os.listdir(class_path):
            if os.path.splitext(file.lower())[1] in image_extensions:
                files.append(file)
        return files
    
    def create_simple_bounding_box(self, image_path):
        """Create a simple bounding box that covers the entire image for classification data"""
        try:
            img = Image.open(image_path)
            width, height = img.size
            
            # Create a bounding box that covers 90% of the image
            margin = 0.05
            x_min = int(width * margin)
            y_min = int(height * margin)
            x_max = int(width * (1 - margin))
            y_max = int(height * (1 - margin))
            
            return [x_min, y_min, x_max, y_max]
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def create_coco_annotation(self, split):
        """Create COCO format annotation for a specific split"""
        coco_format = {
            "info": {
                "description": "Animal Detection Dataset",
                "version": "1.0",
                "year": 2024,
                "contributor": "Animal Detection System",
                "date_created": "2024-01-01"
            },
            "licenses": [],
            "images": [],
            "annotations": [],
            "categories": []
        }
        
        # Add categories
        for class_name, class_id in self.classes.items():
            coco_format["categories"].append({
                "id": class_id,
                "name": class_name,
                "supercategory": "animal"
            })
        
        return coco_format
    
    def process_dataset(self):
        """Process the entire dataset and convert to COCO format"""
        print("Starting dataset preparation...")
        
        # Collect all image files and their classes
        all_data = []
        for class_name in os.listdir(self.dataset_path):
            class_path = os.path.join(self.dataset_path, class_name)
            if os.path.isdir(class_path) and class_name.lower() in self.classes:
                class_files = self.get_image_files(class_path)
                for file in class_files:
                    all_data.append({
                        'file': file,
                        'class': class_name.lower(),
                        'class_id': self.classes[class_name.lower()],
                        'source_path': os.path.join(class_path, file)
                    })
        
        print(f"Found {len(all_data)} images across {len(self.classes)} classes")
        
        # Split data
        train_data, temp_data = train_test_split(all_data, test_size=(1 - self.train_split), random_state=42)
        val_data, test_data = train_test_split(temp_data, test_size=self.test_split/(self.test_split + self.val_split), random_state=42)
        
        print(f"Split: {len(train_data)} train, {len(val_data)} val, {len(test_data)} test")
        
        # Process each split
        for split_name, split_data in [('train', train_data), ('val', val_data), ('test', test_data)]:
            print(f"Processing {split_name} split...")
            coco_annotation = self.create_coco_annotation(split_name)
            
            annotation_id = 1
            image_id = 1
            
            for data in split_data:
                # Copy image to output directory
                src_path = data['source_path']
                dst_path = os.path.join(self.output_path, 'images', split_name, data['file'])
                
                try:
                    # Copy image
                    img = Image.open(src_path)
                    img.save(dst_path)
                    
                    # Get image dimensions
                    width, height = img.size
                    
                    # Add image info
                    coco_annotation["images"].append({
                        "id": image_id,
                        "width": width,
                        "height": height,
                        "file_name": data['file'],
                        "license": 1,
                        "date_captured": "2024-01-01T00:00:00+00:00"
                    })
                    
                    # Create bounding box
                    bbox = self.create_simple_bounding_box(src_path)
                    if bbox:
                        # Calculate area
                        bbox_width = bbox[2] - bbox[0]
                        bbox_height = bbox[3] - bbox[1]
                        area = bbox_width * bbox_height
                        
                        # Add annotation
                        coco_annotation["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": data['class_id'],
                            "bbox": bbox,
                            "area": area,
                            "iscrowd": 0
                        })
                        annotation_id += 1
                    
                    image_id += 1
                    
                except Exception as e:
                    print(f"Error processing {src_path}: {e}")
                    continue
            
            # Save COCO annotation file
            annotation_path = os.path.join(self.output_path, 'annotations', f'instances_{split_name}.json')
            with open(annotation_path, 'w') as f:
                json.dump(coco_annotation, f, indent=2)
            
            print(f"Saved {split_name} annotation: {len(coco_annotation['images'])} images, {len(coco_annotation['annotations'])} annotations")
        
        # Create label map for TensorFlow
        self.create_label_map()
        
        print("Dataset preparation completed!")
    
    def create_label_map(self):
        """Create TensorFlow label map file"""
        label_map_content = []
        for class_name, class_id in sorted(self.classes.items(), key=lambda x: x[1]):
            label_map_content.append(f"item {{\n    id: {class_id}\n    name: '{class_name}'\n}}")
        
        label_map_path = os.path.join(self.output_path, 'label_map.pbtxt')
        with open(label_map_path, 'w') as f:
            f.write('\n\n'.join(label_map_content))
        
        print(f"Created label map: {label_map_path}")

def main():
    parser = argparse.ArgumentParser(description='Prepare animal detection dataset in COCO format')
    parser.add_argument('--dataset_path', type=str, required=True, help='Path to the dataset folder')
    parser.add_argument('--output_path', type=str, required=True, help='Path to output folder')
    parser.add_argument('--train_split', type=float, default=0.8, help='Training split ratio')
    parser.add_argument('--val_split', type=float, default=0.1, help='Validation split ratio')
    parser.add_argument('--test_split', type=float, default=0.1, help='Test split ratio')
    
    args = parser.parse_args()
    
    # Validate splits
    if abs(args.train_split + args.val_split + args.test_split - 1.0) > 0.001:
        print("Error: Split ratios must sum to 1.0")
        return
    
    # Create dataset preparator and run
    preparator = DatasetPreparator(
        dataset_path=args.dataset_path,
        output_path=args.output_path,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split
    )
    
    preparator.process_dataset()

if __name__ == "__main__":
    main()
