import torch
import torchvision
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large, 
    SSDLite320_MobileNet_V3_Large_Weights
)
from torchvision.transforms.functional import to_tensor
from torchvision.utils import draw_bounding_boxes
from PIL import Image
import urllib.request
import matplotlib.pyplot as plt
import os
import sys

# Windows 환경에서 유니코드 출력 지원
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

def main():
    print("🚀 Object Detection Test Script")
    
    # 디바이스 설정 (GPU 지원 확인)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {device}")
    if device.type == 'cuda':
        print(f"  - GPU Name: {torch.cuda.get_device_name(0)}")

    # 모델 가중치 및 라벨 가져오기
    print("📦 Loading model (SSDLite320 MobileNetV3)...")
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights)
    model.eval()     # 평가 모드
    model.to(device) # 장치 이동
    
    # COCO 데이터셋 클래스명 맵핑 가져오기 (예: 1->person, 18->dog)
    category_mapping = weights.meta["categories"]

    # 테스트 이미지 다운로드 및 로딩
    img_url = "https://images.unsplash.com/photo-1543466835-00a7907e9de1?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80"
    img_path = "dog_detection_sample.jpg"
    
    if not os.path.exists(img_path):
        print(f"📥 Downloading sample image to {img_path}...")
        try:
            # 헤더에 User-Agent를 추가하여 403 에러 방지
            req = urllib.request.Request(img_url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response, open(img_path, 'wb') as out_file:
                out_file.write(response.read())
        except Exception as e:
            print(f"⚠️ Failed to download image: {e}")
            return
    
    print("🖼️  Processing image...")
    img = Image.open(img_path).convert("RGB")
    tensor_img = to_tensor(img).to(device)

    # 추론 (Inference)
    print("⚡ Running inference...")
    with torch.no_grad():
        prediction = model([tensor_img])[0]

    # 신뢰도(Confidence Score) 0.5 이상의 객체만 필터링
    score_threshold = 0.5
    mask = prediction['scores'] > score_threshold
    boxes = prediction['boxes'][mask]
    labels = prediction['labels'][mask]
    scores = prediction['scores'][mask]

    # 결과 라벨 문자열 생성 (예: "dog: 0.99")
    labels_str = [
        f"{category_mapping[label.item()]}: {score.item():.2f}"
        for label, score in zip(labels, scores)
    ]

    print(f"\n✅ Detected {len(boxes)} objects (score > {score_threshold}):")
    for l in labels_str:
        print(f"  - {l}")

    # 시각화 (Bounding Box 그리기)
    print("\n🎨 Drawing bounding boxes and visualizing...")
    
    # draw_bounding_boxes는 uint8 타입 텐서(0~255)를 요구하므로 변환
    tensor_img_uint8 = (tensor_img * 255).to(torch.uint8).cpu()
    
    result_img = draw_bounding_boxes(
        tensor_img_uint8, 
        boxes.cpu(), 
        labels=labels_str, 
        colors="red", 
        width=3,          # 선 굵기
        font_size=20      # 폰트 크기 (설치된 환경에 따라 폰트를 지정할 수도 있음)
    )

    # Matplotlib으로 이미지 띄우기 및 저장
    plt.figure(figsize=(10, 8))
    # tensor를 (C, H, W)에서 (H, W, C)로 변환하여 출력
    plt.imshow(result_img.permute(1, 2, 0).numpy())
    plt.axis("off")
    plt.title("Object Detection Result")
    
    save_path = "detection_result.jpg"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    print(f"💾 Result image saved to {os.path.abspath(save_path)}")
    
    # 화면에 팝업창으로 이미지 띄우기
    try:
        plt.show()
    except Exception as e:
        print(f"⚠️ Could not display image popup: {e}")

if __name__ == "__main__":
    main()
