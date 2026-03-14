"""
GPU 경량 이미지 분류 모델 벤치마크 테스트 스크립트
=================================================
대표적인 경량 이미지 분류 모델들의 GPU 추론 성능을 비교 테스트합니다.

테스트 모델:
  1. MobileNetV2       - Google, 모바일/임베디드 특화
  2. MobileNetV3-Small - Google, MobileNetV2 개선판 (소형)
  3. EfficientNet-B0   - Google, NAS 기반 최적 아키텍처
  4. ResNet-18         - Microsoft, 경량 ResNet
  5. ShuffleNetV2-x1.0 - Megvii, 채널 셔플 기반 경량 모델
  6. SqueezeNet 1.1    - DeepScale, 극경량 모델

측정 항목:
  - 모델 파라미터 수
  - 모델 크기 (MB)
  - GPU 추론 시간 (단일 이미지 / 배치)
  - GPU 메모리 사용량
  - Top-1 / Top-5 예측 결과
"""

import sys
import io
import time
import os
import json
import urllib.request

# Windows cp949 콘솔 인코딩 문제 방지
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


# ----------------------------------------------
# 설정
# ----------------------------------------------
BATCH_SIZE = 16          # 배치 추론 테스트용 배치 크기
WARMUP_RUNS = 10         # GPU 워밍업 횟수
BENCHMARK_RUNS = 100     # 벤치마크 반복 횟수
IMAGE_SIZE = 224         # 입력 이미지 크기
TOP_K = 5                # Top-K 예측 출력 수


# ----------------------------------------------
# 테스트 대상 모델 정의
# ----------------------------------------------
MODEL_CONFIGS = {
    "MobileNetV2": {
        "constructor": models.mobilenet_v2,
        "weights": models.MobileNet_V2_Weights.IMAGENET1K_V2,
        "description": "Google | 모바일/엣지 디바이스 특화 경량 모델",
    },
    "MobileNetV3-Small": {
        "constructor": models.mobilenet_v3_small,
        "weights": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
        "description": "Google | MobileNetV2 개선, 소형 버전",
    },
    "EfficientNet-B0": {
        "constructor": models.efficientnet_b0,
        "weights": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "description": "Google | NAS 기반 최적 효율 아키텍처",
    },
    "ResNet-18": {
        "constructor": models.resnet18,
        "weights": models.ResNet18_Weights.IMAGENET1K_V1,
        "description": "Microsoft | 잔차 학습 기반 경량 모델",
    },
    "ShuffleNetV2-x1.0": {
        "constructor": models.shufflenet_v2_x1_0,
        "weights": models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1,
        "description": "Megvii | 채널 셔플 기반 초경량 모델",
    },
    "SqueezeNet 1.1": {
        "constructor": models.squeezenet1_1,
        "weights": models.SqueezeNet1_1_Weights.IMAGENET1K_V1,
        "description": "DeepScale | Fire 모듈 기반 극경량 모델",
    },
}


def get_device():
    """GPU 디바이스를 확인하고 반환합니다."""
    if not torch.cuda.is_available():
        print("[!] CUDA GPU를 사용할 수 없습니다. CPU로 실행합니다.")
        return torch.device("cpu")

    device = torch.device("cuda")
    print(f"[OK] GPU 감지: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA 버전: {torch.version.cuda}")
    print(f"   PyTorch 버전: {torch.__version__}")
    print(f"   GPU 메모리: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    return device


def download_test_image(save_path="test_image.jpg"):
    """테스트용 이미지를 다운로드합니다. (ImageNet 샘플 - 골든 리트리버)"""
    if os.path.exists(save_path):
        print(f"[IMG] 기존 테스트 이미지 사용: {save_path}")
        return save_path

    url = "https://upload.wikimedia.org/wikipedia/commons/thumb/b/bd/Golden_Retriever_Dukedestiny01_dread08.jpg/800px-Golden_Retriever_Dukedestiny01_dread08.jpg"
    print(f"[IMG] 테스트 이미지 다운로드 중...")
    try:
        urllib.request.urlretrieve(url, save_path)
        print(f"   저장 완료: {save_path}")
    except Exception as e:
        print(f"[!] 이미지 다운로드 실패: {e}")
        print("   랜덤 이미지를 생성하여 테스트합니다.")
        # 다운로드 실패 시 랜덤 이미지 생성
        random_img = Image.fromarray(
            (torch.rand(IMAGE_SIZE, IMAGE_SIZE, 3).numpy() * 255).astype("uint8")
        )
        random_img.save(save_path)
    return save_path


def get_imagenet_labels():
    """ImageNet 클래스 라벨을 가져옵니다."""
    labels_path = "imagenet_labels.json"
    if os.path.exists(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            return json.load(f)

    url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    try:
        urllib.request.urlretrieve(url, labels_path)
        with open(labels_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return [f"class_{i}" for i in range(1000)]


def get_preprocessing_transform():
    """ImageNet 표준 전처리 파이프라인을 반환합니다."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def count_parameters(model):
    """모델의 파라미터 수를 계산합니다."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model_size_mb(model):
    """모델의 메모리 크기를 MB로 계산합니다."""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


def measure_gpu_memory(device):
    """현재 GPU 메모리 사용량을 반환합니다."""
    if device.type == "cuda":
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated(device) / (1024 ** 2)  # MB
    return 0.0


def benchmark_inference(model, input_tensor, device, warmup=WARMUP_RUNS, runs=BENCHMARK_RUNS):
    """
    GPU 추론 시간을 벤치마크합니다.
    CUDA 이벤트를 사용하여 정확한 GPU 시간을 측정합니다.
    """
    model.eval()

    # 워밍업 (GPU 커널 컴파일, 메모리 할당 등)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)

    # 벤치마크 측정
    if device.type == "cuda":
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        times = []
        with torch.no_grad():
            for _ in range(runs):
                start_event.record()
                _ = model(input_tensor)
                end_event.record()
                torch.cuda.synchronize()
                times.append(start_event.elapsed_time(end_event))  # ms
    else:
        times = []
        with torch.no_grad():
            for _ in range(runs):
                start = time.perf_counter()
                _ = model(input_tensor)
                end = time.perf_counter()
                times.append((end - start) * 1000)  # ms

    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    return avg_time, min_time, max_time


def predict_top_k(model, input_tensor, labels, k=TOP_K):
    """Top-K 예측 결과를 반환합니다."""
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top_prob, top_idx = torch.topk(probabilities, k)

    results = []
    for i in range(k):
        idx = top_idx[i].item()
        prob = top_prob[i].item()
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        results.append((idx, label, prob))
    return results


def print_separator(char="=", length=70):
    print(char * length)


def print_header(title):
    print()
    print_separator()
    print(f"  {title}")
    print_separator()


def run_benchmark():
    """전체 벤치마크를 실행합니다."""
    print()
    print("+" + "="*70 + "+")
    print("|      GPU 경량 이미지 분류 모델 벤치마크 테스트                      |")
    print("+" + "="*70 + "+")
    print()

    # 1. 디바이스 설정
    print_header("1. 시스템 정보")
    device = get_device()

    # 2. 테스트 이미지 준비
    print_header("2. 테스트 데이터 준비")
    image_path = download_test_image()
    labels = get_imagenet_labels()
    transform = get_preprocessing_transform()

    # 이미지 로드 및 전처리
    img = Image.open(image_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0).to(device)  # [1, 3, 224, 224]
    batch_tensor = input_tensor.repeat(BATCH_SIZE, 1, 1, 1)  # [B, 3, 224, 224]
    print(f"   단일 입력 크기: {list(input_tensor.shape)}")
    print(f"   배치 입력 크기: {list(batch_tensor.shape)} (batch_size={BATCH_SIZE})")

    # 3. 모델별 벤치마크 수행
    print_header("3. 모델별 벤치마크 수행")
    print(f"   워밍업: {WARMUP_RUNS}회 | 벤치마크: {BENCHMARK_RUNS}회 반복 측정")
    print()

    results = []

    for model_name, config in MODEL_CONFIGS.items():
        print(f"  >> {model_name} 로딩 중...")
        print(f"     {config['description']}")

        # 모델 로드
        torch.cuda.empty_cache() if device.type == "cuda" else None
        mem_before = measure_gpu_memory(device)

        model = config["constructor"](weights=config["weights"]).to(device)
        model.eval()

        mem_after = measure_gpu_memory(device)
        model_gpu_mem = mem_after - mem_before

        # 모델 정보
        total_params, trainable_params = count_parameters(model)
        model_size = get_model_size_mb(model)

        # 단일 이미지 추론 벤치마크
        avg_single, min_single, max_single = benchmark_inference(
            model, input_tensor, device
        )

        # 배치 추론 벤치마크
        avg_batch, min_batch, max_batch = benchmark_inference(
            model, batch_tensor, device
        )

        # Top-K 예측
        predictions = predict_top_k(model, input_tensor, labels)

        # 결과 저장
        result = {
            "name": model_name,
            "params": total_params,
            "size_mb": model_size,
            "gpu_mem_mb": model_gpu_mem,
            "single_avg_ms": avg_single,
            "single_min_ms": min_single,
            "single_max_ms": max_single,
            "batch_avg_ms": avg_batch,
            "batch_min_ms": min_batch,
            "batch_max_ms": max_batch,
            "throughput": BATCH_SIZE / (avg_batch / 1000),  # images/sec
            "predictions": predictions,
        }
        results.append(result)

        # 결과 출력
        print(f"     |-- 파라미터: {total_params:,} ({total_params/1e6:.1f}M)")
        print(f"     |-- 모델 크기: {model_size:.1f} MB")
        print(f"     |-- GPU 메모리: {model_gpu_mem:.1f} MB")
        print(f"     |-- 단일 추론: {avg_single:.2f} ms (min: {min_single:.2f}, max: {max_single:.2f})")
        print(f"     |-- 배치 추론: {avg_batch:.2f} ms (batch={BATCH_SIZE})")
        print(f"     |-- 처리량: {result['throughput']:.0f} images/sec")
        print(f"     +-- Top-1 예측: {predictions[0][1]} ({predictions[0][2]*100:.1f}%)")
        print()

        # 메모리 정리
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # 4. 비교 요약 테이블
    print_header("4. 모델 비교 요약")

    # 테이블 헤더
    header = f"{'모델':<22} {'파라미터':>10} {'크기(MB)':>9} {'추론(ms)':>9} {'처리량':>12} {'Top-1 예측':<20}"
    print(f"  {header}")
    print(f"  {'-'*85}")

    for r in results:
        row = (
            f"  {r['name']:<22} "
            f"{r['params']/1e6:>8.1f}M "
            f"{r['size_mb']:>8.1f} "
            f"{r['single_avg_ms']:>8.2f} "
            f"{r['throughput']:>10.0f}/s "
            f"{r['predictions'][0][1]:<20}"
        )
        print(row)

    # 5. Top-K 예측 상세
    print_header("5. Top-5 예측 결과 상세")
    for r in results:
        print(f"\n  [*] {r['name']}")
        for rank, (idx, label, prob) in enumerate(r["predictions"], 1):
            bar = "#" * int(prob * 30)
            print(f"     {rank}. [{idx:>4}] {label:<30} {prob*100:>5.1f}%  {bar}")

    # 6. 최적 모델 추천
    print_header("6. 분석 결과")

    fastest = min(results, key=lambda x: x["single_avg_ms"])
    smallest = min(results, key=lambda x: x["size_mb"])
    highest_throughput = max(results, key=lambda x: x["throughput"])
    least_memory = min(results, key=lambda x: x["gpu_mem_mb"])

    print(f"  [FAST] 가장 빠른 추론:     {fastest['name']} ({fastest['single_avg_ms']:.2f} ms)")
    print(f"  [SMALL] 가장 작은 모델:    {smallest['name']} ({smallest['size_mb']:.1f} MB)")
    print(f"  [THRU] 최고 처리량:        {highest_throughput['name']} ({highest_throughput['throughput']:.0f} img/s)")
    print(f"  [MEM] 최소 GPU 메모리:     {least_memory['name']} ({least_memory['gpu_mem_mb']:.1f} MB)")

    print()
    print_separator()
    print("  [DONE] 벤치마크 완료!")
    print_separator()
    print()


if __name__ == "__main__":
    run_benchmark()
