"""
GPU 이미지 분류 모델 벤치마크 테스트 스크립트
==============================================
대표적인 경량 이미지 분류 모델들을 GPU에서 테스트하고,
추론 속도, 모델 크기, 정확도(Top-5)를 비교합니다.

테스트 모델:
  - MobileNetV2 / MobileNetV3-Small / MobileNetV3-Large
  - EfficientNet-B0
  - ShuffleNet V2 x1.0
  - SqueezeNet 1.1
  - ResNet-18

사용법:
  pip install torch torchvision Pillow rich
  python gpu_image_classification_test.py
  python gpu_image_classification_test.py --image path/to/image.jpg
  python gpu_image_classification_test.py --runs 200
"""

import argparse
import time
import sys
import os
import json
import urllib.request

# Windows 환경에서 유니코드 출력 지원
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────
WARMUP_RUNS = 10        # GPU 워밍업 횟수
DEFAULT_BENCHMARK_RUNS = 100  # 벤치마크 반복 횟수
INPUT_SIZE = 224        # 입력 이미지 크기

# 테스트할 모델 목록 (이름, 모델 생성 함수, 가중치)
MODEL_CONFIGS = [
    ("MobileNetV2",        models.mobilenet_v2,       models.MobileNet_V2_Weights.DEFAULT),
    ("MobileNetV3-Small",  models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
    ("MobileNetV3-Large",  models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.DEFAULT),
    ("EfficientNet-B0",    models.efficientnet_b0,    models.EfficientNet_B0_Weights.DEFAULT),
    ("ShuffleNetV2-x1.0",  models.shufflenet_v2_x1_0, models.ShuffleNet_V2_X1_0_Weights.DEFAULT),
    ("SqueezeNet-1.1",     models.squeezenet1_1,      models.SqueezeNet1_1_Weights.DEFAULT),
    ("ResNet-18",          models.resnet18,            models.ResNet18_Weights.DEFAULT),
]


def get_device():
    """GPU 사용 가능 여부 확인 및 디바이스 반환"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"  🖥️  GPU: {gpu_name}")
        print(f"  💾 VRAM: {gpu_mem:.1f} GB")
        print(f"  🔧 CUDA: {torch.version.cuda}")
        print(f"  📦 PyTorch: {torch.__version__}")
    else:
        device = torch.device("cpu")
        print("  ⚠️  CUDA GPU를 사용할 수 없습니다. CPU 모드로 실행합니다.")
        print(f"  📦 PyTorch: {torch.__version__}")
    return device


def load_imagenet_labels():
    """ImageNet 클래스 라벨 로드"""
    labels_url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    cache_path = os.path.join(os.path.dirname(__file__), ".imagenet_labels.json")

    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    try:
        print("  📥 ImageNet 라벨 다운로드 중...")
        response = urllib.request.urlopen(labels_url, timeout=10)
        labels = json.loads(response.read().decode())
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(labels, f)
        return labels
    except Exception as e:
        print(f"  ⚠️  라벨 다운로드 실패: {e}")
        return [f"class_{i}" for i in range(1000)]


def get_transform():
    """ImageNet 표준 전처리 파이프라인"""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def load_test_image(image_path=None):
    """테스트 이미지 로드 (없으면 샘플 이미지 다운로드)"""
    transform = get_transform()

    if image_path and os.path.exists(image_path):
        print(f"  🖼️  이미지 로드: {image_path}")
        img = Image.open(image_path).convert("RGB")
        return transform(img).unsqueeze(0), image_path

    # 샘플 이미지 다운로드 (골든 리트리버)
    sample_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/b/bd/Golden_Retriever_Dukedestaton.jpg/800px-Golden_Retriever_Dukedestaton.jpg"
    sample_path = os.path.join(os.path.dirname(__file__), ".sample_test_image.jpg")

    if not os.path.exists(sample_path):
        try:
            print("  📥 샘플 테스트 이미지 다운로드 중...")
            urllib.request.urlretrieve(sample_url, sample_path)
        except Exception:
            print("  ⚠️  샘플 이미지 다운로드 실패. 랜덤 텐서를 사용합니다.")
            dummy = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
            return dummy, "(랜덤 텐서)"

    img = Image.open(sample_path).convert("RGB")
    return transform(img).unsqueeze(0), sample_path


def count_parameters(model):
    """모델 파라미터 수 계산"""
    return sum(p.numel() for p in model.parameters())


def get_model_size_mb(model):
    """모델 크기(MB) 추정"""
    total_bytes = 0
    for p in model.parameters():
        total_bytes += p.nelement() * p.element_size()
    for b in model.buffers():
        total_bytes += b.nelement() * b.element_size()
    return total_bytes / (1024 ** 2)


def benchmark_inference(model, input_tensor, device, num_runs, warmup_runs):
    """추론 속도 벤치마크"""
    input_tensor = input_tensor.to(device)

    # 워밍업
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(input_tensor)

    # GPU 동기화 후 벤치마크
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _ = model(input_tensor)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))  # ms
            else:
                t0 = time.perf_counter()
                _ = model(input_tensor)
                t1 = time.perf_counter()
                times.append((t1 - t0) * 1000)  # ms

    return {
        "mean_ms": sum(times) / len(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "std_ms": (sum((t - sum(times)/len(times))**2 for t in times) / len(times)) ** 0.5,
    }


def get_top_k_predictions(model, input_tensor, device, labels, k=5):
    """Top-K 예측 결과 반환"""
    input_tensor = input_tensor.to(device)
    with torch.no_grad():
        output = model(input_tensor)
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    top_k = torch.topk(probabilities, k)

    results = []
    for i in range(k):
        idx = top_k.indices[i].item()
        prob = top_k.values[i].item()
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        results.append((label, prob))
    return results


def format_number(n):
    """숫자를 읽기 쉬운 형태로 변환 (예: 3.4M)"""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def print_separator(char="─", length=80):
    print(char * length)


def run_benchmark(args):
    """메인 벤치마크 실행"""
    num_runs = args.runs

    print()
    print_separator("═")
    print("  🚀 GPU 이미지 분류 모델 벤치마크 테스트")
    print_separator("═")
    print()

    # 1) 디바이스 정보
    print("📋 시스템 정보")
    print_separator()
    device = get_device()
    print()

    # 2) 이미지 & 라벨 로드
    print("📋 테스트 데이터 준비")
    print_separator()
    input_tensor, img_info = load_test_image(args.image)
    labels = load_imagenet_labels()
    print(f"  📐 입력 크기: {list(input_tensor.shape)}")
    print()

    # 3) 모델별 벤치마크
    results = []

    for idx, (name, model_fn, weights) in enumerate(MODEL_CONFIGS, 1):
        print(f"[{idx}/{len(MODEL_CONFIGS)}] 🔄 {name} 테스트 중...")
        print_separator("·")

        # 모델 로드
        t0 = time.perf_counter()
        model = model_fn(weights=weights)
        model.eval()
        model.to(device)
        load_time = (time.perf_counter() - t0) * 1000

        # 모델 정보
        num_params = count_parameters(model)
        model_size = get_model_size_mb(model)

        # 벤치마크
        bench = benchmark_inference(model, input_tensor, device, num_runs, WARMUP_RUNS)

        # Top-5 예측
        top5 = get_top_k_predictions(model, input_tensor, device, labels, k=5)

        result = {
            "name": name,
            "params": num_params,
            "size_mb": model_size,
            "load_time_ms": load_time,
            **bench,
            "top5": top5,
            "fps": 1000.0 / bench["mean_ms"] if bench["mean_ms"] > 0 else 0,
        }
        results.append(result)

        # 즉시 결과 출력
        print(f"  파라미터: {format_number(num_params):>8s} | "
              f"크기: {model_size:>6.1f} MB | "
              f"로드: {load_time:>7.1f} ms")
        print(f"  추론 평균: {bench['mean_ms']:>6.2f} ms | "
              f"최소: {bench['min_ms']:>6.2f} ms | "
              f"최대: {bench['max_ms']:>6.2f} ms | "
              f"FPS: {result['fps']:>7.1f}")
        print(f"  Top-5 예측:")
        for rank, (label, prob) in enumerate(top5, 1):
            bar = "█" * int(prob * 30)
            print(f"    {rank}. {label:<30s} {prob*100:>5.1f}% {bar}")
        print()

        # 메모리 정리
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ──────────────────────────────────────────
    # 4) 종합 비교표
    # ──────────────────────────────────────────
    print()
    print_separator("═")
    print("  📊 종합 비교 결과")
    print_separator("═")
    print()

    # 헤더
    header = (f"  {'모델':<22s} │ {'파라미터':>8s} │ {'크기(MB)':>8s} │ "
              f"{'평균(ms)':>8s} │ {'최소(ms)':>8s} │ {'FPS':>8s} │ {'Top-1 예측':>20s} │ {'확률':>6s}")
    print(header)
    print("  " + "─" * 22 + "─┼─" + "─" * 8 + "─┼─" + "─" * 8 + "─┼─" +
          "─" * 8 + "─┼─" + "─" * 8 + "─┼─" + "─" * 8 + "─┼─" +
          "─" * 20 + "─┼─" + "─" * 6)

    for r in results:
        top1_label, top1_prob = r["top5"][0]
        print(f"  {r['name']:<22s} │ {format_number(r['params']):>8s} │ "
              f"{r['size_mb']:>8.1f} │ {r['mean_ms']:>8.2f} │ "
              f"{r['min_ms']:>8.2f} │ {r['fps']:>8.1f} │ "
              f"{top1_label:>20s} │ {top1_prob*100:>5.1f}%")

    print()

    # 5) 최고 성능 모델 하이라이트
    fastest = min(results, key=lambda x: x["mean_ms"])
    smallest = min(results, key=lambda x: x["size_mb"])
    lightest = min(results, key=lambda x: x["params"])

    print("🏆 하이라이트")
    print_separator()
    print(f"  ⚡ 가장 빠른 모델:  {fastest['name']} ({fastest['mean_ms']:.2f} ms, {fastest['fps']:.0f} FPS)")
    print(f"  📦 가장 작은 모델:  {smallest['name']} ({smallest['size_mb']:.1f} MB)")
    print(f"  🪶 가장 가벼운 모델: {lightest['name']} ({format_number(lightest['params'])} params)")
    print()
    print_separator("═")
    print(f"  ✅ 벤치마크 완료 (반복 횟수: {num_runs}회, 워밍업: {WARMUP_RUNS}회)")
    print_separator("═")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GPU 경량 이미지 분류 모델 벤치마크 테스트",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--image", type=str, default=None,
        help="테스트에 사용할 이미지 경로 (미지정 시 샘플 이미지 자동 다운로드)"
    )
    parser.add_argument(
        "--runs", type=int, default=DEFAULT_BENCHMARK_RUNS,
        help=f"벤치마크 반복 횟수 (기본값: {DEFAULT_BENCHMARK_RUNS})"
    )
    args = parser.parse_args()
    run_benchmark(args)
