"""
GPU 객체 탐지(Object Detection) 벤치마크 및 시각화 테스트 스크립트
===================================================================
경량 객체 탐지 모델들을 사용하여 이미지를 추론하고, 결과를 시각화합니다.
"""

import sys
import io
import time
import os
import urllib.request
import urllib.error

# Windows cp949 콘솔 인코딩 문제 방지
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import torch
import torchvision
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    ssd300_vgg16,
    SSD300_VGG16_Weights,
    retinanet_resnet50_fpn_v2,
    RetinaNet_ResNet50_FPN_V2_Weights
)
import torchvision.transforms.functional as F
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ----------------------------------------------
# 설정
# ----------------------------------------------
SCORE_THRESHOLD = 0.5    # 객체 탐지 신뢰도 임계값
IMAGE_PATH = "od_test_image.jpg"
RESULT_PATH = "od_result.png"

# COCO 데이터셋 라벨 (Torchvision 기본 탐지 모델은 주로 COCO로 학습됨)
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack', 'umbrella', 'N/A', 'N/A',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'N/A', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
    'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table',
    'N/A', 'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# ----------------------------------------------
# 테스트 대상 모델 정의
# ----------------------------------------------
MODEL_CONFIGS = {
    "Faster R-CNN (MobileNetV3)": {
        "constructor": fasterrcnn_mobilenet_v3_large_320_fpn,
        "weights": FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT,
        "description": "빠르고 가벼운 MobileNetV3 기반 Faster R-CNN"
    },
    "SSD300 (VGG16)": {
        "constructor": ssd300_vgg16,
        "weights": SSD300_VGG16_Weights.DEFAULT,
        "description": "1-Stage Detector의 대표격인 SSD"
    },
    "RetinaNet (ResNet50)": {
        "constructor": retinanet_resnet50_fpn_v2,
        "weights": RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT,
        "description": "Focal Loss 기반 고성능 1-Stage Detector"
    }
}

def get_device():
    if not torch.cuda.is_available():
        print("[!] CUDA GPU를 사용할 수 없습니다. CPU로 실행합니다.")
        return torch.device("cpu")
    device = torch.device("cuda")
    print(f"[OK] GPU 감지: {torch.cuda.get_device_name(0)}")
    return device

def download_test_image():
    if os.path.exists(IMAGE_PATH):
        print(f"[IMG] 기존 테스트 이미지 사용: {IMAGE_PATH}")
        return
    
    # PyTorch 공식 튜토리얼 이미지 (dog)
    url = "https://raw.githubusercontent.com/pytorch/hub/master/images/dog.jpg"
    print(f"[IMG] 객체 탐지용 테스트 이미지 다운로드 중...")
    
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    try:
        with urllib.request.urlopen(req) as response, open(IMAGE_PATH, 'wb') as out_file:
            out_file.write(response.read())
        print(f"   저장 완료: {IMAGE_PATH}")
    except Exception as e:
        print(f"[!] 이미지 다운로드 실패: {e}")
        # fallback img
        img = Image.new('RGB', (800, 600), color = (73, 109, 137))
        img.save(IMAGE_PATH)


def plot_results(img, boxes, labels, scores, title):
    """Matplotlib를 사용하여 바운딩 박스를 시각화합니다."""
    fig, ax = plt.subplots(1, figsize=(12, 9))
    ax.imshow(img)
    
    for box, label, score in zip(boxes, labels, scores):
        if score < SCORE_THRESHOLD:
            continue
            
        x1, y1, x2, y2 = box
        width = x2 - x1
        height = y2 - y1
        
        # 바운딩 박스 그리기
        rect = patches.Rectangle((x1, y1), width, height, linewidth=2, edgecolor='red', facecolor='none')
        ax.add_patch(rect)
        
        # 라벨 및 텍스트 표시
        class_name = COCO_INSTANCE_CATEGORY_NAMES[label] if label < len(COCO_INSTANCE_CATEGORY_NAMES) else f"N/A({label})"
        text = f"{class_name} : {score:.2f}"
        
        # 텍스트 백그라운드
        ax.text(x1, y1 - 5, text, color='white', fontsize=12, fontweight='bold',
                bbox=dict(facecolor='red', alpha=0.5, edgecolor='none', pad=2))

    plt.axis('off')
    plt.title(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(RESULT_PATH)
    plt.close()
    print(f"   [OK] 시각화 결과 저장 완료: {RESULT_PATH}")

def run_object_detection():
    print()
    print("+" + "="*70 + "+")
    print("|      GPU 객체 탐지(Object Detection) 모델 벤치마크 및 시각화        |")
    print("+" + "="*70 + "+")
    print()

    device = get_device()
    download_test_image()
    
    # 이미지 로드 (PIL -> Tensor)
    original_img = Image.open(IMAGE_PATH).convert("RGB")
    tensor_img = F.to_tensor(original_img).unsqueeze(0).to(device)

    print("\n[테스트 시작]")
    for model_name, config in MODEL_CONFIGS.items():
        print("-" * 50)
        print(f" >> {model_name} 로딩 및 추론 중...")
        
        # 모델 로드 및 추론
        model = config["constructor"](weights=config["weights"]).to(device)
        model.eval()
        
        # 워밍업
        with torch.no_grad():
            model(tensor_img)
            
        # 정확한 시간 측정
        torch.cuda.synchronize() if device.type == "cuda" else None
        start_time = time.perf_counter()
        
        with torch.no_grad():
            predictions = model(tensor_img)[0]
            
        torch.cuda.synchronize() if device.type == "cuda" else None
        end_time = time.perf_counter()
        infer_time = (end_time - start_time) * 1000
        
        # 결과 파싱
        boxes = predictions['boxes'].cpu().numpy()
        labels = predictions['labels'].cpu().numpy()
        scores = predictions['scores'].cpu().numpy()
        
        # 유효 탐지 수 계산
        valid_detections = sum(scores >= SCORE_THRESHOLD)
        print(f"   |-- 추론 시간: {infer_time:.2f} ms")
        print(f"   |-- 탐지된 객체 수(Score >= {SCORE_THRESHOLD}): {valid_detections}개")
        
        # 메모리 정리
        del model
        torch.cuda.empty_cache()

        # 마지막으로 추론한 모델(성능 좋은 모델)의 결과를 시각화
        if model_name == "Faster R-CNN (MobileNetV3)":
            print(f"   |-- {model_name} 결과 시각화 중...")
            plot_results(original_img, boxes, labels, scores, title=f"{model_name} Detection Results")

    print("-" * 50)
    print(" [DONE] 모든 테스트 및 시각화가 완료되었습니다.")
    print()

if __name__ == "__main__":
    run_object_detection()
