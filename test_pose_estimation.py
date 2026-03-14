import argparse
import urllib.request
import os
import cv2
from ultralytics import YOLO

def download_image(url, save_path):
    print(f"기본 이미지를 {url}에서 다운로드 중...")
    urllib.request.urlretrieve(url, save_path)
    print(f"이미지가 {save_path}에 저장되었습니다.")

def main():
    parser = argparse.ArgumentParser(description="YOLOv8을 이용한 가벼운 포즈 추정 테스트 스크립트")
    parser.add_argument("--image", type=str, help="입력 이미지 경로. 제공되지 않으면 기본 이미지를 사용합니다.")
    args = parser.parse_args()

    # 이미지 경로 결정
    image_path = args.image
    if not image_path:
        print("이미지가 제공되지 않았습니다. 기본 이미지를 다운로드합니다...")
        # ultralytics 저장소에서 사람이 포함된 샘플 이미지를 사용합니다.
        default_url = "https://raw.githubusercontent.com/ultralytics/yolov5/master/data/images/bus.jpg"
        image_path = "default_pose_test.jpg"
        if not os.path.exists(image_path):
            download_image(default_url, image_path)
        else:
            print(f"기존에 다운로드된 기본 이미지를 사용합니다: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"오류: {image_path}에서 이미지를 찾을 수 없습니다.")
        return

    # 가벼운 포즈 추정 모델 로드 (yolov8n-pose.pt는 nano 버전으로 매우 가볍고 빠릅니다)
    print("YOLOv8n-pose 모델을 로딩 중...")
    model = YOLO("yolov8n-pose.pt")

    # 추론 실행
    print(f"{image_path}에 대해 추론을 실행 중...")
    results = model(image_path)

    # 결과 시각화
    for i, result in enumerate(results):
        # result.plot()은 원본 이미지에 뼈대(skeleton)와 경계 상자(bounding box)를 추가합니다.
        annotated_frame = result.plot()
        
        # 결과 저장
        output_path = f"output_pose_{i}.jpg"
        cv2.imwrite(output_path, annotated_frame)
        print(f"시각화 결과가 {output_path}에 저장되었습니다.")

        # 환경에 따라 이미지 창을 띄웁니다.
        try:
            print("이미지 창에서 아무 키나 누르시면 창이 닫힙니다...")
            cv2.imshow("Pose Estimation", annotated_frame)
            cv2.waitKey(0) # 사용자가 임의의 키를 누를 때까지 대기
            cv2.destroyAllWindows()
        except cv2.error as e:
            print("이미지를 직접 표시할 수 없습니다 (GUI 창을 지원하지 않는 환경일 수 있습니다).")

if __name__ == "__main__":
    main()
