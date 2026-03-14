import argparse
import os
import time
from deepface import DeepFace

def verify_faces(img1_path, img2_path, model_name='VGG-Face', distance_metric='cosine', threshold=None):
    """
    Verifies if two images represent the same person using DeepFace.
    """
    print(f"Comparing '{img1_path}' and '{img2_path}'...")
    print(f"Using model: {model_name}, Metric: {distance_metric}")
    
    start_time = time.time()
    
    try:
        # Define threshold mapping for different models/metrics if not provided
        # deepface normally handles thresholds internally if not specified,
        # but the user requested setting a threshold parameter.
        
        # We can pass enforce_detection=False to avoid crashing if a face is not perfectly detected
        result = DeepFace.verify(
            img1_path=img1_path, 
            img2_path=img2_path, 
            model_name=model_name,
            distance_metric=distance_metric,
            enforce_detection=False
        )
        
        elapsed_time = time.time() - start_time
        
        # Result dictionary contains:
        # 'verified': bool
        # 'distance': float
        # 'threshold': float
        # 'model': str
        # 'distance_metric': str
        
        distance = result.get('distance')
        default_threshold = result.get('threshold')
        
        # Use user-provided threshold if given, else use model's default
        actual_threshold = threshold if threshold is not None else default_threshold
        
        # A smaller distance means higher similarity.
        # Verified is True if distance <= threshold
        is_same_person = distance <= actual_threshold if actual_threshold is not None else result.get('verified')
        
        print("-" * 40)
        print(f"Match Result      : {'[동일 인물입니다!]' if is_same_person else '[다른 인물입니다!]'}")
        print(f"Distance (유사도) : {distance:.4f} (작을수록 유사함)")
        print(f"Threshold (임계값): {actual_threshold:.4f}")
        print(f"Is Same Person    : {is_same_person}")
        print(f"Time Taken        : {elapsed_time:.2f} seconds")
        print("-" * 40)
        
        return is_same_person, distance
        
    except Exception as e:
        print(f"Error during verification: {e}")
        return False, None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Face Recognition with DeepFace")
    parser.add_argument("--img1", required=True, help="Path to the first image")
    parser.add_argument("--img2", required=True, help="Path to the second image")
    parser.add_argument("--threshold", type=float, default=None, 
                        help="Similarity distance threshold (default: model-specific, usually around 0.40 for VGG-Face/cosine)")
    parser.add_argument("--model", type=str, default="VGG-Face",
                        help="Model to use: VGG-Face, Facenet, Facenet512, OpenFace, DeepFace, DeepID, ArcFace, Dlib, SFace")
    parser.add_argument("--metric", type=str, default="cosine",
                        help="Distance metric: cosine, euclidean, euclidean_l2")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.img1):
        print(f"Error: Output image 1 '{args.img1}' not found.")
        exit(1)
        
    if not os.path.exists(args.img2):
        print(f"Error: Output image 2 '{args.img2}' not found.")
        exit(1)
        
    verify_faces(args.img1, args.img2, args.model, args.metric, args.threshold)
