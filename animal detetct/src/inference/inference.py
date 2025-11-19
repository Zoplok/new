import os
import sys
import argparse
import numpy as np
import cv2
import tensorflow as tf
from object_detection.utils import label_map_util
from object_detection.utils import visualization_utils as viz_utils
from object_detection.builders import model_builder
from object_detection.utils import config_util
import time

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

class AnimalDetector:
    def __init__(self, model_dir, label_map_path, confidence_threshold=0.5):
        """Initialize the animal detector"""
        self.model_dir = model_dir
        self.label_map_path = label_map_path
        self.confidence_threshold = confidence_threshold
        
        # Load model
        self.detection_model = self.load_model()
        
        # Load label map
        self.category_index = label_map_util.create_category_index_from_labelmap(
            label_map_path, use_display_name=True
        )
        
        print(f"Model loaded from {model_dir}")
        print(f"Detection threshold: {confidence_threshold}")
    
    def load_model(self):
        """Load the trained model"""
        print(f"Loading model from {self.model_dir}...")
        
        # Load pipeline config
        pipeline_config = os.path.join(self.model_dir, 'pipeline.config')
        configs = config_util.get_configs_from_pipeline_file(pipeline_config)
        model_config = configs['model']
        detection_model = model_builder.build(model_config, is_training=False)
        
        # Restore checkpoint
        ckpt = tf.compat.v2.train.Checkpoint(model=detection_model)
        ckpt.restore(os.path.join(self.model_dir, 'checkpoint', 'ckpt-0')).expect_partial()
        
        return detection_model
    
    def detect_animals(self, image_np):
        """Detect animals in an image"""
        # Add batch dimension
        input_tensor = tf.convert_to_tensor(image_np)
        input_tensor = input_tensor[tf.newaxis, ...]
        
        # Run inference
        detections = self.detection_model(input_tensor)
        
        # All outputs are batches, so remove batch dimension
        num_detections = int(detections.pop('num_detections'))
        detections = {key: value[0, :num_detections].numpy() for key, value in detections.items()}
        detections['num_detections'] = num_detections
        detections['detection_classes'] = detections['detection_classes'].astype(np.int64)
        
        return detections
    
    def visualize_detections(self, image_np, detections):
        """Visualize detection results"""
        # Filter by confidence threshold
        valid_detections = detections['detection_scores'] >= self.confidence_threshold
        
        # Apply filter
        filtered_detections = {
            'detection_boxes': detections['detection_boxes'][valid_detections],
            'detection_classes': detections['detection_classes'][valid_detections],
            'detection_scores': detections['detection_scores'][valid_detections]
        }
        
        # Visualize
        viz_utils.visualize_boxes_and_labels_on_image_array(
            image_np,
            filtered_detections['detection_boxes'],
            filtered_detections['detection_classes'],
            filtered_detections['detection_scores'],
            self.category_index,
            use_normalized_coordinates=True,
            max_boxes_to_draw=200,
            min_score_thresh=self.confidence_threshold,
            agnostic_mode=False
        )
        
        return image_np
    
    def process_image(self, image_path, output_path=None):
        """Process a single image"""
        # Load image
        image_np = cv2.imread(image_path)
        if image_np is None:
            print(f"Error: Could not load image {image_path}")
            return None
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        
        # Detect animals
        detections = self.detect_animals(image_rgb)
        
        # Print detection results
        valid_detections = detections['detection_scores'] >= self.confidence_threshold
        num_detections = np.sum(valid_detections)
        
        print(f"Detected {num_detections} animals in {os.path.basename(image_path)}:")
        
        for i in range(len(detections['detection_classes'])):
            if detections['detection_scores'][i] >= self.confidence_threshold:
                class_id = detections['detection_classes'][i]
                class_name = self.category_index.get(class_id, {'name': 'unknown'})['name']
                confidence = detections['detection_scores'][i]
                print(f"  - {class_name}: {confidence:.3f}")
        
        # Visualize
        image_with_detections = self.visualize_detections(image_rgb.copy(), detections)
        
        # Convert back to BGR for saving
        image_with_detections_bgr = cv2.cvtColor(image_with_detections, cv2.COLOR_RGB2BGR)
        
        # Save or return result
        if output_path:
            cv2.imwrite(output_path, image_with_detections_bgr)
            print(f"Result saved to {output_path}")
        
        return image_with_detections_bgr
    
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
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect animals
            detections = self.detect_animals(frame_rgb)
            
            # Count detections
            valid_detections = detections['detection_scores'] >= self.confidence_threshold
            num_detections = np.sum(valid_detections)
            total_detections += num_detections
            
            # Visualize
            frame_with_detections = self.visualize_detections(frame_rgb.copy(), detections)
            
            # Convert back to BGR
            frame_with_detections_bgr = cv2.cvtColor(frame_with_detections, cv2.COLOR_RGB2BGR)
            
            # Write frame
            if writer:
                writer.write(frame_with_detections_bgr)
            
            # Show live
            if show_live:
                cv2.imshow('Animal Detection', frame_with_detections_bgr)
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
        print(f"Average detections per frame: {total_detections/frame_count:.2f}")
        
        if output_path:
            print(f"Output saved to {output_path}")
    
    def process_webcam(self, camera_id=0, window_name="Animal Detection"):
        """Process live webcam feed"""
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print(f"Error: Could not open camera {camera_id}")
            return
        
        print("Starting webcam detection. Press 'q' to quit.")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Detect animals
            detections = self.detect_animals(frame_rgb)
            
            # Count detections
            valid_detections = detections['detection_scores'] >= self.confidence_threshold
            num_detections = np.sum(valid_detections)
            
            # Calculate FPS
            frame_count += 1
            if frame_count % 10 == 0:
                elapsed_time = time.time() - start_time
                fps = frame_count / elapsed_time
                print(f"FPS: {fps:.1f}, Detections: {num_detections}")
            
            # Visualize
            frame_with_detections = self.visualize_detections(frame_rgb.copy(), detections)
            
            # Convert back to BGR
            frame_with_detections_bgr = cv2.cvtColor(frame_with_detections, cv2.COLOR_RGB2BGR)
            
            # Show
            cv2.imshow(window_name, frame_with_detections_bgr)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam detection stopped.")

def main():
    parser = argparse.ArgumentParser(description='Animal Detection Inference')
    parser.add_argument('--model_dir', type=str, required=True, help='Path to trained model directory')
    parser.add_argument('--label_map_path', type=str, required=True, help='Path to label map file')
    parser.add_argument('--confidence_threshold', type=float, default=0.5, help='Confidence threshold')
    
    subparsers = parser.add_subparsers(dest='mode', help='Detection mode')
    
    # Image mode
    image_parser = subparsers.add_parser('image', help='Detect in image')
    image_parser.add_argument('--input', type=str, required=True, help='Input image path')
    image_parser.add_argument('--output', type=str, help='Output image path')
    
    # Video mode
    video_parser = subparsers.add_parser('video', help='Detect in video')
    video_parser.add_argument('--input', type=str, required=True, help='Input video path')
    video_parser.add_argument('--output', type=str, help='Output video path')
    video_parser.add_argument('--show', action='store_true', help='Show live processing')
    
    # Webcam mode
    webcam_parser = subparsers.add_parser('webcam', help='Detect from webcam')
    webcam_parser.add_argument('--camera_id', type=int, default=0, help='Camera ID')
    
    args = parser.parse_args()
    
    if not args.mode:
        parser.print_help()
        return
    
    # Setup environment
    setup_environment()
    
    # Initialize detector
    detector = AnimalDetector(
        model_dir=args.model_dir,
        label_map_path=args.label_map_path,
        confidence_threshold=args.confidence_threshold
    )
    
    # Run detection
    if args.mode == 'image':
        detector.process_image(args.input, args.output)
    elif args.mode == 'video':
        detector.process_video(args.input, args.output, args.show)
    elif args.mode == 'webcam':
        detector.process_webcam(args.camera_id)

if __name__ == "__main__":
    main()
