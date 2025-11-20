import os
import argparse
import cv2
import torch
import torch.nn as nn
import numpy as np
from facenet_pytorch import MTCNN
from scipy.spatial import distance as dist # Import untuk perhitungan EAR/MAR
import sys
# Pastikan jalur impor ini benar untuk struktur proyek Anda
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import lib.models as models
from lib.config import config, update_config
from lib.core.evaluation import decode_preds

# --- Fungsi Perhitungan EAR & MAR (Asumsi 68 Landmark - 300W) ---
def eye_aspect_ratio(eye):
    # Eye (6 titik): Vertikal (1, 5) dan (2, 4), Horizontal (0, 3)
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    if C == 0:
        # Jika jarak horizontal mata nol, rasio tidak terdefinisi (atau 0, tergantung kebutuhan)
        return 0.0 # Mengembalikan 0.0 sebagai nilai aman
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(mouth):
    # Mouth (8 titik luar): Vertikal (1, 7), (2, 6), (3, 5), Horizontal (0, 4)
    A = dist.euclidean(mouth[1], mouth[7]) 
    B = dist.euclidean(mouth[2], mouth[6])
    C = dist.euclidean(mouth[3], mouth[5])
    D = dist.euclidean(mouth[0], mouth[4])
    
    # --- MODIFIKASI: Pencegahan Pembagian Nol ---
    if D == 0:
        # Jika jarak horizontal mulut nol, rasio tidak terdefinisi (atau 0, tergantung kebutuhan)
        return 0.0 # Mengembalikan 0.0 sebagai nilai aman
    # -------------------------------------------
    
    # Formula MAR yang umum:
    mar = (A + B + C) / (3.0 * D)
    return mar
# -------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description='Inference on video for facial landmark detection and metric calculation')
    parser.add_argument('--cfg', help='experiment configuration filename', type=str,
                        default='experiments/wflw/face_alignment_wflw_hrnet_w18.yaml')
    parser.add_argument('--model-file', help='model parameters', type=str,
                        default='hrnetv2_pretrained/HR18-WFLW.pth')
    parser.add_argument('--video-path', help='path to input video', type=str,
                        default='data/custom/input_video.mp4')
    # MODIFIKASI: Jadikan default None. Jika None, video tidak disimpan.
    parser.add_argument('--output-video-path', help='path to save output video (optional)', type=str,
                        default=None)
    # MODIFIKASI: Pastikan path NPZ selalu ada, misal defaultnya dari video input.
    parser.add_argument('--output-npz-path', help='path to save output NPZ metrics', type=str,
                        default='data/custom/output_metrics.npz') 
    parser.add_argument('--num-landmarks', help='number of landmarks (e.g., 68 for 300W, 98 for WFLW)', type=int,
                        default=98)
    args = parser.parse_args()
    update_config(config, args)
    return args


def main():
    args = parse_args()

    # Tentukan device secara otomatis (GPU/CPU)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Menggunakan device: {device}")

    # Initialize model
    config.defrost()
    config.MODEL.INIT_WEIGHTS = False
    config.MODEL.NUM_JOINTS = args.num_landmarks 
    config.freeze()
    model = models.get_face_alignment_net(config)
    state_dict = torch.load(args.model_file, map_location=device)

    # ... (Load state_dict logic) ...
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace('module.', '') if key.startswith('module.') else key
        new_state_dict[new_key] = value

    if 'fc.weight' in new_state_dict and new_state_dict['fc.weight'].shape[0] != args.num_landmarks:
        print(f"Adjusting fc layer for {args.num_landmarks} landmarks")
        new_state_dict['fc.weight'] = new_state_dict['fc.weight'][:args.num_landmarks]
        new_state_dict['fc.bias'] = new_state_dict['fc.bias'][:args.num_landmarks]

    try:
        model.load_state_dict(new_state_dict, strict=True)
    except RuntimeError as e:
        print(f"Warning: {e}. Attempting to load state_dict with strict=False")
        model.load_state_dict(new_state_dict, strict=False)
    
    model.eval()
    model.to(device)

    # Initialize face detector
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

    # 🌟 MODIFIKASI 1: Inisialisasi video writer secara kondisional
    out = None
    if args.output_video_path:
        print(f"Video output akan disimpan ke: {args.output_video_path}")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output_video_path, fourcc, fps, (frame_width, frame_height))
        if not out.isOpened():
            cap.release()
            raise IOError(f"Cannot open video writer for: {args.output_video_path}")
    else:
        print("Parameter --output-video-path tidak diberikan. Hanya akan menyimpan file NPZ.")
    # ----------------------------------------------------------------------------------
        
    # Inisialisasi list untuk menyimpan data EAR dan MAR
    ear_list = []
    mar_list = []

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        print(f"Processing frame {frame_count}/{total_frames}")

        # Detect faces
        boxes, _ = mtcnn.detect(frame)
        
        # Inisialisasi EAR/MAR untuk frame ini (NaN jika tidak ada wajah terdeteksi)
        current_ear = np.nan
        current_mar = np.nan
        
        if boxes is not None:
            box = boxes[0]
            x1, y1, x2, y2 = map(int, box)
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                print(f"Empty face crop in frame {frame_count}, skipping")
                
                # Tambahkan out.write(frame) ke dalam kondisi if out is not None
                if out is not None: 
                    out.write(frame)
                    
                ear_list.append(current_ear)
                mar_list.append(current_mar)
                continue
                
            face = cv2.resize(face, (256, 256))

            # Prepare input for the model
            input = np.copy(face).astype(np.float32)
            input = (input / 255.0 - mean) / std
            input = torch.from_numpy(input).permute(2, 0, 1).unsqueeze(0).to(device)

            # Run inference
            with torch.no_grad():
                output = model(input)
            
            score_map = output.data.cpu() 
            center = torch.tensor([[128.0, 128.0]]).to(device)
            scale = torch.tensor([1.28]).to(device)
            preds = decode_preds(score_map, center.cpu(), scale.cpu(), [64, 64])

            landmarks = preds[0].cpu().numpy()
            face_width, face_height = x2 - x1, y2 - y1
            
            # --- Bagian Analisis (EAR & MAR) ---
            if args.num_landmarks == 68:
                # Landmark (0-67): Mata Kiri: 36-41, Mulut Luar: 60-67
                left_eye_indices = list(range(36, 42))
                mouth_indices = list(range(60, 68)) 
                
                left_eye_pts = landmarks[left_eye_indices]
                mouth_pts = landmarks[mouth_indices]
                
                current_ear = eye_aspect_ratio(left_eye_pts)
                current_mar = mouth_aspect_ratio(mouth_pts)

                # Opsional: Tampilkan nilai EAR/MAR di frame (hanya jika video akan dibuat)
                if out is not None:
                    cv2.putText(frame, f"EAR: {current_ear:.2f}", (50, 50), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(frame, f"MAR: {current_mar:.2f}", (50, 100), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)


            # --- Bagian Visualisasi (Video Output) ---
            if out is not None: # Gambar landmark hanya jika video akan dibuat
                for x, y in landmarks:
                    x_orig = int(x1 + (x / 256.0) * face_width)
                    y_orig = int(y1 + (y / 256.0) * face_height)
                    cv2.circle(frame, (x_orig, y_orig), 2, (0, 0, 255), -1)

        # Simpan hasil EAR dan MAR (bernilai NaN jika tidak terdeteksi)
        ear_list.append(current_ear)
        mar_list.append(current_mar)

        # 🌟 MODIFIKASI 2a: Write frame to output video secara kondisional
        if out is not None:
            out.write(frame)

    # Release resources
    cap.release()
    # 🌟 MODIFIKASI 2b: Release out secara kondisional
    if out is not None:
        out.release()
        cv2.destroyAllWindows()
    # -------------------------------------------------------------
    
    # Simpan data EAR dan MAR ke file .npz (SELALU DILAKUKAN)
    np.savez(args.output_npz_path, 
             ear=np.array(ear_list), 
             mar=np.array(mar_list), 
             frames=np.arange(len(ear_list)))

    print("\n✅ Proses Selesai!")
    if args.output_video_path:
        print(f"Video output disimpan ke: {args.output_video_path}")
    print(f"Data metrik (EAR/MAR) disimpan ke: {args.output_npz_path}")

# Pastikan Anda juga telah mengubah 'parse_args()' agar 'default=None' untuk '--output-video-path'
# dan pastikan Anda memiliki fungsi 'eye_aspect_ratio' dan 'mouth_aspect_ratio' yang diperlukan
# di bagian atas skrip.
if __name__ == '__main__':
    main()