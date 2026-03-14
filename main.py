"""
FastAPI 딥러닝 통합 API 서버
============================
5개 딥러닝 모델을 각각의 엔드포인트로 제공합니다.

엔드포인트:
  POST /api/face-recognition   - 얼굴 인식 (DeepFace)
  POST /api/ocr                - OCR (EasyOCR)
  POST /api/pose-estimation    - 포즈 추정 (YOLOv8n-pose)
  POST /api/object-detection   - 객체 탐지 (SSDLite320 MobileNetV3)
  POST /api/image-classification - 이미지 분류 (torchvision 모델)

사용법:
  conda activate prj1
  uvicorn main:app --host 0.0.0.0 --port 8000
"""

import base64
import io
import json
import os
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms.functional import to_tensor
from ultralytics import YOLO

# Windows 환경에서 유니코드 출력 지원
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ──────────────────────────────────────────────
# 전역 모델 저장소
# ──────────────────────────────────────────────
loaded_models = {}

# Image Classification 모델 설정
CLASSIFICATION_MODELS = {
    "MobileNetV2": (models.mobilenet_v2, models.MobileNet_V2_Weights.DEFAULT),
    "MobileNetV3-Small": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
    "MobileNetV3-Large": (models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
    "EfficientNet-B0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
    "ShuffleNetV2-x1.0": (models.shufflenet_v2_x1_0, models.ShuffleNet_V2_X1_0_Weights.DEFAULT),
    "SqueezeNet-1.1": (models.squeezenet1_1, models.SqueezeNet1_1_Weights.DEFAULT),
    "ResNet-18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
}


def get_device():
    """GPU 사용 가능 여부 확인 및 디바이스 반환"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_imagenet_labels():
    """ImageNet 클래스 라벨 로드"""
    cache_path = os.path.join(os.path.dirname(__file__), ".imagenet_labels.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    import urllib.request
    labels_url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    try:
        response = urllib.request.urlopen(labels_url, timeout=10)
        labels = json.loads(response.read().decode())
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(labels, f)
        return labels
    except Exception:
        return [f"class_{i}" for i in range(1000)]


def get_classification_transform():
    """ImageNet 표준 전처리 파이프라인"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# ──────────────────────────────────────────────
# Lifespan: 서버 시작/종료 시 모델 로드/해제
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    device = get_device()
    print(f"🖥️  Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # 1) EasyOCR Reader
    print("📦 Loading EasyOCR reader (ko, en)...")
    import easyocr
    loaded_models["ocr_reader"] = easyocr.Reader(["ko", "en"], gpu=torch.cuda.is_available())

    # 2) YOLOv8n-pose
    print("📦 Loading YOLOv8n-pose model...")
    loaded_models["pose_model"] = YOLO("yolov8n-pose.pt")

    # 3) SSDLite320 - Object Detection
    print("📦 Loading SSDLite320 MobileNetV3 (Object Detection)...")
    od_weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    od_model = ssdlite320_mobilenet_v3_large(weights=od_weights)
    od_model.eval()
    od_model.to(device)
    loaded_models["od_model"] = od_model
    loaded_models["od_categories"] = od_weights.meta["categories"]

    # 4) Image Classification - 기본 모델 (MobileNetV3-Small) 미리 로드
    print("📦 Loading default classification model (MobileNetV3-Small)...")
    default_cls_name = "MobileNetV3-Small"
    cls_fn, cls_weights = CLASSIFICATION_MODELS[default_cls_name]
    cls_model = cls_fn(weights=cls_weights)
    cls_model.eval()
    cls_model.to(device)
    loaded_models["cls_models"] = {default_cls_name: cls_model}
    loaded_models["cls_transform"] = get_classification_transform()
    loaded_models["imagenet_labels"] = load_imagenet_labels()

    # 5) Image to Story (BLIP)
    print("📦 Loading BLIP Image Captioning model...")
    try:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        # 로컬 테스트용 경량 모델 적용
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model.eval()
        blip_model.to(device)
        loaded_models["story_processor"] = processor
        loaded_models["story_model"] = blip_model
        print("✅ BLIP Image Captioning model loaded.")
    except Exception as e:
        print(f"⚠️ Failed to load BLIP model: {e}")

    # 공통
    loaded_models["device"] = device

    print("✅ 모든 모델 로드 완료! 서버 준비됨.")
    yield

    # 정리
    loaded_models.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("🛑 서버 종료. 모델 해제 완료.")


# ──────────────────────────────────────────────
# FastAPI 앱 생성
# ──────────────────────────────────────────────
app = FastAPI(
    title="딥러닝 통합 API 서버",
    description="Face Recognition, OCR, Pose Estimation, Object Detection, Image Classification",
    version="1.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory="templates")


# ──────────────────────────────────────────────
# 유틸리티
# ──────────────────────────────────────────────
async def save_upload_to_temp(upload: UploadFile, suffix: str = ".jpg") -> str:
    """UploadFile을 임시파일로 저장하고 경로 반환"""
    content = await upload.read()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(content)
    tmp.close()
    return tmp.name


def upload_to_pil(content: bytes) -> Image.Image:
    """바이트를 PIL Image로 변환"""
    return Image.open(io.BytesIO(content)).convert("RGB")


def numpy_to_base64(img_array: np.ndarray, fmt: str = ".jpg") -> str:
    """numpy 이미지 배열을 base64 문자열로 변환"""
    _, buffer = cv2.imencode(fmt, img_array)
    return base64.b64encode(buffer).decode("utf-8")


# ──────────────────────────────────────────────
# 1. Face Recognition
# ──────────────────────────────────────────────
@app.post("/api/face-recognition")
async def face_recognition(
    image1: UploadFile = File(..., description="첫 번째 얼굴 이미지"),
    image2: UploadFile = File(..., description="두 번째 얼굴 이미지"),
    model: str = Form("VGG-Face", description="모델: VGG-Face, Facenet, ArcFace 등"),
    metric: str = Form("cosine", description="거리 메트릭: cosine, euclidean, euclidean_l2"),
    threshold: Optional[float] = Form(None, description="유사도 임계값 (미지정 시 모델 기본값)"),
):
    """두 얼굴 이미지를 비교하여 동일 인물 여부를 판별합니다."""
    tmp1 = None
    tmp2 = None
    try:
        from deepface import DeepFace

        tmp1 = await save_upload_to_temp(image1)
        tmp2 = await save_upload_to_temp(image2)

        start_time = time.time()
        result = DeepFace.verify(
            img1_path=tmp1,
            img2_path=tmp2,
            model_name=model,
            distance_metric=metric,
            enforce_detection=False,
        )
        elapsed = time.time() - start_time

        distance = result.get("distance")
        default_threshold = result.get("threshold")
        actual_threshold = threshold if threshold is not None else default_threshold
        is_same = distance <= actual_threshold if actual_threshold is not None else result.get("verified")

        return {
            "is_same_person": is_same,
            "distance": round(distance, 4),
            "threshold": round(actual_threshold, 4) if actual_threshold else None,
            "model": model,
            "metric": metric,
            "elapsed_seconds": round(elapsed, 3),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Face recognition error: {str(e)}")
    finally:
        for path in [tmp1, tmp2]:
            if path and os.path.exists(path):
                os.unlink(path)


# ──────────────────────────────────────────────
# 2. OCR
# ──────────────────────────────────────────────
@app.post("/api/ocr")
async def ocr(
    image: UploadFile = File(..., description="OCR 대상 이미지"),
    languages: str = Form("ko,en", description="인식 언어 (콤마 구분, 예: ko,en)"),
):
    """이미지에서 텍스트를 인식합니다 (한글/영문 지원)."""
    tmp_path = None
    try:
        reader = loaded_models["ocr_reader"]
        
        # 임시 파일 대신 OpenCV로 메모리에서 직접 읽기 (알파 채널 제거 효과)
        content = await image.read()
        nparr = np.frombuffer(content, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        start_time = time.time()
        results = reader.readtext(img_bgr)
        elapsed = time.time() - start_time

        ocr_results = []
        for item in results:
            bbox = item[0]
            text = item[1]
            confidence = item[2] if len(item) > 2 else 0.0
            # bbox는 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] 형태
            ocr_results.append({
                "text": text,
                "confidence": round(float(confidence), 4),
                "bounding_box": {
                    "top_left": [int(bbox[0][0]), int(bbox[0][1])],
                    "top_right": [int(bbox[1][0]), int(bbox[1][1])],
                    "bottom_right": [int(bbox[2][0]), int(bbox[2][1])],
                    "bottom_left": [int(bbox[3][0]), int(bbox[3][1])],
                },
            })

        return {
            "results": ocr_results,
            "total_detected": len(ocr_results),
            "languages": languages,
            "elapsed_seconds": round(elapsed, 3),
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"OCR error: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ──────────────────────────────────────────────
# 3. Pose Estimation
# ──────────────────────────────────────────────
@app.post("/api/pose-estimation")
async def pose_estimation(
    image: UploadFile = File(..., description="포즈 추정 대상 이미지"),
):
    """이미지에서 사람의 포즈(키포인트)를 추정합니다."""
    tmp_path = None
    try:
        model = loaded_models["pose_model"]
        tmp_path = await save_upload_to_temp(image)

        start_time = time.time()
        results = model(tmp_path)
        elapsed = time.time() - start_time

        # COCO 키포인트 이름
        keypoint_names = [
            "nose", "left_eye", "right_eye", "left_ear", "right_ear",
            "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle",
        ]

        persons = []
        for result in results:
            if result.keypoints is not None:
                keypoints_data = result.keypoints.data.cpu().numpy()
                for person_kps in keypoints_data:
                    keypoints = {}
                    for i, name in enumerate(keypoint_names):
                        if i < len(person_kps):
                            x, y = float(person_kps[i][0]), float(person_kps[i][1])
                            conf = float(person_kps[i][2]) if person_kps.shape[1] > 2 else 1.0
                            keypoints[name] = {"x": round(x, 1), "y": round(y, 1), "confidence": round(conf, 3)}
                    persons.append({"keypoints": keypoints})

            # 시각화 이미지 생성
            annotated = result.plot()
            vis_base64 = numpy_to_base64(annotated)

        return {
            "persons": persons,
            "total_persons": len(persons),
            "elapsed_seconds": round(elapsed, 3),
            "visualized_image_base64": vis_base64 if results else None,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pose estimation error: {str(e)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ──────────────────────────────────────────────
# 4. Object Detection
# ──────────────────────────────────────────────
@app.post("/api/object-detection")
async def object_detection(
    image: UploadFile = File(..., description="객체 탐지 대상 이미지"),
    score_threshold: float = Form(0.5, description="신뢰도 임계값 (0.0 ~ 1.0)"),
):
    """이미지에서 객체를 탐지합니다."""
    try:
        device = loaded_models["device"]
        model = loaded_models["od_model"]
        categories = loaded_models["od_categories"]

        content = await image.read()
        pil_img = upload_to_pil(content)
        tensor_img = to_tensor(pil_img).to(device)

        start_time = time.time()
        with torch.no_grad():
            prediction = model([tensor_img])[0]
        elapsed = time.time() - start_time

        mask = prediction["scores"] > score_threshold
        boxes = prediction["boxes"][mask].cpu().numpy()
        labels = prediction["labels"][mask].cpu().numpy()
        scores = prediction["scores"][mask].cpu().numpy()

        img_np = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        detections = []
        for box, label, score in zip(boxes, labels, scores):
            x_min, y_min, x_max, y_max = [int(v) for v in box]
            cat_name = categories[int(label)]
            conf = float(score)

            # Bounding Box Draw
            cv2.rectangle(img_np, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            text = f"{cat_name} {conf:.2f}"
            cv2.putText(img_np, text, (x_min, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            detections.append({
                "label": cat_name,
                "confidence": round(conf, 4),
                "bounding_box": {
                    "x_min": round(float(box[0]), 1),
                    "y_min": round(float(box[1]), 1),
                    "x_max": round(float(box[2]), 1),
                    "y_max": round(float(box[3]), 1),
                },
            })

        vis_base64 = numpy_to_base64(img_np)

        return {
            "detections": detections,
            "total_detected": len(detections),
            "score_threshold": score_threshold,
            "elapsed_seconds": round(elapsed, 3),
            "visualized_image_base64": vis_base64,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Object detection error: {str(e)}")


# ──────────────────────────────────────────────
# 5. Image Classification
# ──────────────────────────────────────────────
@app.post("/api/image-classification")
async def image_classification(
    image: UploadFile = File(..., description="분류 대상 이미지"),
    model_name: str = Form(
        "MobileNetV3-Small",
        description="모델 선택: MobileNetV2, MobileNetV3-Small, MobileNetV3-Large, "
                    "EfficientNet-B0, ShuffleNetV2-x1.0, SqueezeNet-1.1, ResNet-18",
    ),
    top_k: int = Form(5, description="상위 K개 결과 반환"),
):
    """이미지를 분류하고 Top-K 예측 결과를 반환합니다."""
    try:
        device = loaded_models["device"]
        labels = loaded_models["imagenet_labels"]
        transform = loaded_models["cls_transform"]

        # 요청된 모델이 이미 로드되어 있는지 확인
        if model_name not in loaded_models["cls_models"]:
            if model_name not in CLASSIFICATION_MODELS:
                available = ", ".join(CLASSIFICATION_MODELS.keys())
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown model: {model_name}. Available: {available}",
                )
            # 온디맨드 모델 로드
            print(f"📦 Loading classification model: {model_name}...")
            cls_fn, cls_weights = CLASSIFICATION_MODELS[model_name]
            cls_model = cls_fn(weights=cls_weights)
            cls_model.eval()
            cls_model.to(device)
            loaded_models["cls_models"][model_name] = cls_model

        model = loaded_models["cls_models"][model_name]

        content = await image.read()
        pil_img = upload_to_pil(content)
        input_tensor = transform(pil_img).unsqueeze(0).to(device)

        start_time = time.time()
        with torch.no_grad():
            output = model(input_tensor)
        elapsed = time.time() - start_time

        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top_k_result = torch.topk(probabilities, min(top_k, len(probabilities)))

        predictions = []
        for i in range(len(top_k_result.indices)):
            idx = top_k_result.indices[i].item()
            prob = top_k_result.values[i].item()
            label = labels[idx] if idx < len(labels) else f"class_{idx}"
            predictions.append({
                "rank": i + 1,
                "label": label,
                "probability": round(prob, 4),
                "percentage": f"{prob * 100:.2f}%",
            })

        return {
            "predictions": predictions,
            "model_name": model_name,
            "top_k": top_k,
            "elapsed_seconds": round(elapsed, 3),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image classification error: {str(e)}")


# ──────────────────────────────────────────────
# 6. Image to Story (Image Captioning)
# ──────────────────────────────────────────────
@app.post("/api/image-to-story")
async def image_to_story(
    image: UploadFile = File(..., description="스토리를 추출할 이미지"),
):
    """이미지를 분석하여 분위기와 짧은 스토리라인을 생성합니다."""
    try:
        device = loaded_models.get("device")
        if "story_model" not in loaded_models:
            raise HTTPException(status_code=500, detail="Story model is not loaded. Ensure 'transformers' is installed.")
        
        processor = loaded_models["story_processor"]
        model = loaded_models["story_model"]

        content = await image.read()
        pil_img = upload_to_pil(content)

        start_time = time.time()
        
        # 프롬프트 없이 기본 이미지 캡셔닝
        inputs = processor(pil_img, return_tensors="pt").to(device)
        
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=50)
        
        # 생성된 텍스트 디코딩
        caption = processor.decode(out[0], skip_special_tokens=True)
        elapsed = time.time() - start_time

        # 분위기(Mood) 추출 - 간단한 키워드 매칭 프로토타입
        caption_lower = caption.lower()
        mood_keywords = {
            "Sunny & Bright": ["sun", "beach", "bright", "day", "light", "yellow"],
            "Dark & Mysterious": ["dark", "night", "black", "shadow", "moon"],
            "Joyful & Happy": ["smile", "happy", "laugh", "play", "friends", "party", "dog"],
            "Melancholic": ["rain", "cloud", "grey", "storm", "sad", "alone"],
            "Urban & Dynamic": ["city", "street", "car", "building", "road", "people"],
            "Nature & Peaceful": ["nature", "tree", "forest", "grass", "mountain", "animal", "flower", "cat", "bird", "park"],
            "Calm & Serene": ["water", "sea", "ocean", "river", "lake", "calm", "sit", "sleep"],
            "Cozy & Warm": ["food", "eat", "drink", "table", "kitchen", "coffee", "room", "bed"]
        }
        
        moods = []
        for mood, keywords in mood_keywords.items():
            if any(w in caption_lower for w in keywords):
                moods.append(mood)
                
        if not moods:
            moods.append("Neutral / Everyday")
        
        # 중복 방지를 위해 최대 2개만 선택
        mood_str = ", ".join(moods[:2])
        main_mood = moods[0].split(' & ')[0].lower()
        
        # 스토리라인 생성 (주어진 캡션을 기반으로 약간의 윤색)
        # 영어로 생성된 캡션을 자연스러운 소개 문구로 감싸기
        story_text = f"This image tells a story of {caption}. It captures a beautiful moment in time, where the atmosphere feels predominantly {main_mood}. The scene vividly invites the viewer to step into this snippet of life and imagine the events unfolding around it."

        return {
            "caption": caption,
            "mood": mood_str,
            "storyline": story_text,
            "elapsed_seconds": round(elapsed, 3)
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Image to story error: {str(e)}")


# ──────────────────────────────────────────────
# 프론트엔드 - 객체 탐지
# ──────────────────────────────────────────────
@app.get("/frontend/object-detection", response_class=HTMLResponse)
async def object_detection_page(request: Request):
    """객체 탐지 웹 UI"""
    return templates.TemplateResponse("object_detection.html", {"request": request})


@app.get("/frontend/image-to-story", response_class=HTMLResponse)
async def image_to_story_page(request: Request):
    """Image-to-Story 웹 UI"""
    return templates.TemplateResponse("image_to_story.html", {"request": request})


# ──────────────────────────────────────────────
# 루트 / 헬스체크
# ──────────────────────────────────────────────
@app.get("/")
async def root():
    """API 서버 상태 확인"""
    return {
        "status": "running",
        "endpoints": [
            "POST /api/face-recognition",
            "POST /api/ocr",
            "POST /api/pose-estimation",
            "POST /api/object-detection",
            "POST /api/image-classification",
            "POST /api/image-to-story",
        ],
        "frontends": [
            "GET /frontend/object-detection",
            "GET /frontend/image-to-story",
        ],
        "docs": "/docs",
    }
