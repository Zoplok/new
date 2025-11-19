import os
import json
import tensorflow as tf
from object_detection.utils import dataset_util
from object_detection.utils import label_map_util
import argparse

def create_tf_record(json_annotation_path, image_dir, output_path, label_map_path):
    """Create TFRecord from COCO JSON annotation"""
    
    # Load label map
    label_map = label_map_util.get_label_map_dict(label_map_path)
    
    # Load COCO annotation
    with open(json_annotation_path, 'r') as f:
        coco_data = json.load(f)
    
    # Create category mapping
    category_map = {}
    for category in coco_data['categories']:
        category_map[category['id']] = category['name']
    
    # Create image mapping
    image_map = {}
    for image in coco_data['images']:
        image_map[image['id']] = image
    
    writer = tf.io.TFRecordWriter(output_path)
    
    for annotation in coco_data['annotations']:
        image_info = image_map[annotation['image_id']]
        category_name = category_map[annotation['category_id']]
        
        if category_name not in label_map:
            continue
        
        # Get image path
        image_path = os.path.join(image_dir, image_info['file_name'])
        
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            continue
        
        # Read image
        with tf.io.gfile.GFile(image_path, 'rb') as fid:
            encoded_jpg = fid.read()
        
        # Create TFRecord example
        width = image_info['width']
        height = image_info['height']
        
        xmin = annotation['bbox'][0] / width
        ymin = annotation['bbox'][1] / height
        xmax = (annotation['bbox'][0] + annotation['bbox'][2]) / width
        ymax = (annotation['bbox'][1] + annotation['bbox'][3]) / height
        
        example = tf.train.Example(features=tf.train.Features(feature={
            'image/height': dataset_util.int64_feature(height),
            'image/width': dataset_util.int64_feature(width),
            'image/filename': dataset_util.bytes_feature(image_info['file_name'].encode('utf8')),
            'image/source_id': dataset_util.bytes_feature(str(image_info['id']).encode('utf8')),
            'image/encoded': dataset_util.bytes_feature(encoded_jpg),
            'image/format': dataset_util.bytes_feature('jpeg'.encode('utf8')),
            'image/object/bbox/xmin': dataset_util.float_list_feature([xmin]),
            'image/object/bbox/xmax': dataset_util.float_list_feature([xmax]),
            'image/object/bbox/ymin': dataset_util.float_list_feature([ymin]),
            'image/object/bbox/ymax': dataset_util.float_list_feature([ymax]),
            'image/object/class/text': dataset_util.bytes_list_feature([category_name.encode('utf8')]),
            'image/object/class/label': dataset_util.int64_list_feature([label_map[category_name]]),
        }))
        
        writer.write(example.SerializeToString())
    
    writer.close()
    print(f"Created TFRecord: {output_path}")

def main():
    parser = argparse.ArgumentParser(description='Create TFRecords from COCO annotations')
    parser.add_argument('--annotation_path', type=str, required=True, help='Path to COCO annotation JSON')
    parser.add_argument('--image_dir', type=str, required=True, help='Path to image directory')
    parser.add_argument('--output_path', type=str, required=True, help='Output TFRecord path')
    parser.add_argument('--label_map_path', type=str, required=True, help='Path to label map file')
    
    args = parser.parse_args()
    
    create_tf_record(
        args.annotation_path,
        args.image_dir,
        args.output_path,
        args.label_map_path
    )

if __name__ == "__main__":
    main()
