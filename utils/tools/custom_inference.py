import os
import argparse
import cv2
import torch
import numpy as np
from facenet_pytorch import MTCNN
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import lib.models as models
from lib.config import config, update_config
from lib.core.evaluation import decode_preds

def parse_args():
    parser = argparse.ArgumentParser(description='Inference on custom dataset')
    parser.add_argument('--cfg', help='experiment configuration filename', type=str,
                        default='experiments/wflw/face_alignment_wflw_hrnet_w18.yaml')
    parser.add_argument('--model-file', help='model parameters', type=str,
                        default='hrnetv2_pretrained/HR18-WFLW.pth')
    parser.add_argument('--image-dir', help='directory containing input images', type=str,
                        default='data/custom/images')
    parser.add_argument('--output-dir', help='directory to save output images', type=str,
                        default='data/custom/output')
    args = parser.parse_args()
    update_config(config, args)
    return args

def main():
    args = parse_args()

    # Initialize model
    config.defrost()
    config.MODEL.INIT_WEIGHTS = False
    config.freeze()
    model = models.get_face_alignment_net(config)
    state_dict = torch.load(args.model_file, map_location=torch.device('cpu'))  # Updated line
    model.load_state_dict(state_dict)
    model.eval()

    # Initialize face detector
    mtcnn = MTCNN(image_size=256, margin=20, device='cpu')  # Explicitly set to CPU

    # Image normalization parameters
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process each image in the input directory
    for image_name in os.listdir(args.image_dir):
        image_path = os.path.join(args.image_dir, image_name)
        if not image_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        # Read and preprocess image
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Failed to load image: {image_path}")
            continue

        # Detect faces
        boxes, _ = mtcnn.detect(frame)
        if boxes is None:
            print(f"No faces detected in {image_name}")
            continue

        # Process the first detected face (you can modify to handle multiple faces)
        box = boxes[0]
        x1, y1, x2, y2 = map(int, box)
        face = frame[y1:y2, x1:x2]
        face = cv2.resize(face, (256, 256))

        # Prepare input for the model
        input = np.copy(face).astype(np.float32)
        input = (input / 255.0 - mean) / std
        input = torch.from_numpy(input).permute(2, 0, 1).unsqueeze(0)

        # Run inference
        with torch.no_grad():
            output = model(input)
        score_map = output.data.cpu()
        center = torch.tensor([[128.0, 128.0]])  # Center of 256x256 image
        scale = torch.tensor([1.28])  # Approximate scale
        preds = decode_preds(score_map, center, scale, [64, 64])

        # Draw landmarks on the face
        for x, y in preds[0]:
            x, y = int(x), int(y)
            cv2.circle(face, (x, y), 2, (0, 0, 255), -1)

        # Save output image
        output_path = os.path.join(args.output_dir, f"output_{image_name}")
        cv2.imwrite(output_path, face)
        print(f"Processed {image_name}, output saved to {output_path}")

if __name__ == '__main__':
    main()