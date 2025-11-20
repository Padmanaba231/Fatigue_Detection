import os
import argparse
import cv2
import torch
import torch.nn as nn
import numpy as np
from facenet_pytorch import MTCNN
import sys
# Pastikan jalur impor ini benar untuk struktur proyek Anda
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import lib.models as models
from lib.config import config, update_config
from lib.core.evaluation import decode_preds

def parse_args():
    parser = argparse.ArgumentParser(description='Inference on video for facial landmark detection')
    parser.add_argument('--cfg', help='experiment configuration filename', type=str,
                        default='experiments/wflw/face_alignment_wflw_hrnet_w18.yaml')
    parser.add_argument('--model-file', help='model parameters', type=str,
                        default='hrnetv2_pretrained/HR18-WFLW.pth')
    parser.add_argument('--video-path', help='path to input video', type=str,
                        default='data/custom/input_video.mp4')
    parser.add_argument('--output-path', help='path to save output video', type=str,
                        default='data/custom/output_video.mp4')
    parser.add_argument('--num-landmarks', help='number of landmarks (e.g., 68 for 300W, 98 for WFLW)', type=int,
                        default=98)
    args = parser.parse_args()
    update_config(config, args)
    return args

def main():
    args = parse_args()
    
    # 🌟 MODIFIKASI 1: Tentukan device secara otomatis (GPU/CPU)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Menggunakan device: {device}")

    # Initialize model
    config.defrost()
    config.MODEL.INIT_WEIGHTS = False
    config.MODEL.NUM_JOINTS = args.num_landmarks 
    config.freeze()
    model = models.get_face_alignment_net(config)
    
    # Muat model ke device yang ditentukan
    state_dict = torch.load(args.model_file, map_location=device)

    # Remove 'module.' prefix from state_dict keys if present (fix for DataParallel)
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace('module.', '') if key.startswith('module.') else key
        new_state_dict[new_key] = value

    # Check and adjust for final layer mismatch
    if 'fc.weight' in new_state_dict and new_state_dict['fc.weight'].shape[0] != args.num_landmarks:
        print(f"Adjusting fc layer for {args.num_landmarks} landmarks")
        # Pastikan kita memotong bobot di CPU sebelum memuatnya, karena CPU lebih aman untuk operasi numpy/list
        new_state_dict['fc.weight'] = new_state_dict['fc.weight'][:args.num_landmarks]
        new_state_dict['fc.bias'] = new_state_dict['fc.bias'][:args.num_landmarks]

    try:
        model.load_state_dict(new_state_dict, strict=True)
    except RuntimeError as e:
        print(f"Warning: {e}. Attempting to load state_dict with strict=False")
        model.load_state_dict(new_state_dict, strict=False)
    
    model.eval()
    # 🌟 MODIFIKASI 2: Pindahkan model ke device (GPU/CPU)
    model.to(device)

    # Initialize face detector
    # 🌟 MODIFIKASI 3: Inisialisasi MTCNN di device yang sama
    mtcnn = MTCNN(image_size=256, margin=20, device=device)

    # Image normalization parameters
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # Open video
    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {args.video_path}")

    # Get video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_path, fourcc, fps, (frame_width, frame_height))
    if not out.isOpened():
        cap.release()
        raise IOError(f"Cannot open video writer for: {args.output_path}")

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        print(f"Processing frame {frame_count}/{total_frames}")

        # Detect faces
        # MTCNN akan menggunakan device yang diinisialisasi (GPU jika tersedia)
        boxes, _ = mtcnn.detect(frame) 
        
        if boxes is not None:
            # Process the first detected face
            box = boxes[0]
            x1, y1, x2, y2 = map(int, box)
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                print(f"Empty face crop in frame {frame_count}, skipping")
                out.write(frame)
                continue
            face = cv2.resize(face, (256, 256))

            # Prepare input for the model
            input = np.copy(face).astype(np.float32)
            input = (input / 255.0 - mean) / std
            input = torch.from_numpy(input).permute(2, 0, 1).unsqueeze(0)
            
            # 🌟 MODIFIKASI 4: Pindahkan tensor input ke device
            input = input.to(device) 

            # Run inference
            with torch.no_grad():
                output = model(input)
            
            # 🌟 MODIFIKASI 5: Pindahkan score map kembali ke CPU untuk post-processing (decode_preds)
            score_map = output.data.cpu() 
            
            # 🌟 MODIFIKASI 6: Tensors center dan scale di device, lalu pindahkan ke CPU jika decode_preds memerlukannya di CPU
            center = torch.tensor([[128.0, 128.0]]).to(device)
            scale = torch.tensor([1.28]).to(device)
            
            # Asumsi decode_preds hanya menerima tensor CPU
            preds = decode_preds(score_map, center.cpu(), scale.cpu(), [64, 64])

            # Scale keypoints back to original frame coordinates (operasi CPU)
            face_width, face_height = x2 - x1, y2 - y1
            for x, y in preds[0]:
                x_orig = int(x1 + (x / 256.0) * face_width)
                y_orig = int(y1 + (y / 256.0) * face_height)
                cv2.circle(frame, (x_orig, y_orig), 2, (0, 0, 255), -1)

        # Write frame to output video
        out.write(frame)

    # Release resources
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Output video saved to {args.output_path}")

if __name__ == '__main__':
    main()