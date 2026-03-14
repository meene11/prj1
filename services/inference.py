import os
import io
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import ssl

# ==========================================
# 1. 모델 Lazy Loading을 위한 전역 변수
# ==========================================
# GPU 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Image Classification
clf_model = None
clf_transform = None
imagenet_labels = None

# Pose Estimation
pose_model = None

# OCR
ocr_reader = None

# Object Detection
od_model = None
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


# ==========================================
# 2. 이미지 분류 (Classification)
# ==========================================
def load_classification_model():
    global clf_model, clf_transform, imagenet_labels
    if clf_model is None:
        import torchvision.models as models
        import json
        import urllib.request
        
        print("[Inference] Loading MobileNetV3-Small Classification Model...")
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        clf_model = models.mobilenet_v3_small(weights=weights).to(device)
        clf_model.eval()
        
        clf_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # 레이블 로드
        labels_path = "imagenet_labels.json"
        if os.path.exists(labels_path):
            with open(labels_path, "r", encoding="utf-8") as f:
                imagenet_labels = json.load(f)
        else:
            try:
                url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
                urllib.request.urlretrieve(url, labels_path)
                with open(labels_path, "r", encoding="utf-8") as f:
                    imagenet_labels = json.load(f)
            except:
                imagenet_labels = [f"class_{i}" for i in range(1000)]

def predict_classification(image: Image.Image):
    load_classification_model()
    input_tensor = clf_transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = clf_model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top_prob, top_idx = torch.topk(probabilities, 5)
        
    results = []
    for i in range(5):
        idx = top_idx[i].item()
        prob = top_prob[i].item()
        label = imagenet_labels[idx] if idx < len(imagenet_labels) else f"class_{idx}"
        results.append({"class_index": idx, "label": label, "probability": float(prob)})
        
    return results


# ==========================================
# 3. 포즈 추정 (Pose Estimation)
# ==========================================
def load_pose_model():
    global pose_model
    if pose_model is None:
        from ultralytics import YOLO
        print("[Inference] Loading YOLOv8n-pose Model...")
        pose_model = YOLO('yolov8n-pose.pt')

def predict_pose_estimation(image: Image.Image):
    load_pose_model()
    # Ultralytics는 PIL.Image도 입력으로 그대로 받습니다.
    results = pose_model(image, verbose=False)
    
    result = results[0]
    
    persons = []
    if result.keypoints is not None and result.keypoints.has_visible:
        # keypoints.data shape: (N, 17, 3), N은 사람 수, 17개 관절, [x, y, confidence]
        kpts = result.keypoints.data.cpu().numpy()
        boxes = result.boxes.xyxy.cpu().numpy()
        
        for i in range(len(kpts)):
            person_kpts = kpts[i] # (17, 3)
            # 변환: 리스트 형태로 직렬화
            points_list = []
            for pt in person_kpts:
                points_list.append({
                    "x": float(pt[0]),
                    "y": float(pt[1]),
                    "confidence": float(pt[2])
                })
                
            box = boxes[i]
            persons.append({
                "person_index": i,
                "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                "keypoints": points_list
            })
            
    return {"persons": persons}


# ==========================================
# 4. OCR
# ==========================================
def load_ocr_model():
    global ocr_reader
    if ocr_reader is None:
        import easyocr
        ssl._create_default_https_context = ssl._create_unverified_context
        print("[Inference] Loading EasyOCR Model...")
        # ko, en 언어, GPU 활성화 설정
        ocr_reader = easyocr.Reader(['ko', 'en'], gpu=torch.cuda.is_available())

def predict_ocr(image: Image.Image):
    load_ocr_model()
    # EasyOCR은 numpy 배열 (RGB)을 입력으로 받을 수 있습니다.
    img_array = np.array(image)
    
    # readtext 수행
    results = ocr_reader.readtext(img_array)
    
    text_data = []
    for (bbox, text, prob) in results:
        # bbox [Top-Left, Top-Right, Bottom-Right, Bottom-Left] - 각 [x,y] 형태
        bbox = [[int(pt[0]), int(pt[1])] for pt in bbox]
        text_data.append({
            "text": text,
            "confidence": float(prob),
            "bbox": bbox
        })
        
    return text_data


# ==========================================
# 5. 객체 탐지 (Object Detection)
# ==========================================
def load_od_model():
    global od_model
    if od_model is None:
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
        print("[Inference] Loading Faster R-CNN MobileNetV3 Model...")
        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        od_model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights).to(device)
        od_model.eval()

def predict_object_detection(image: Image.Image, score_threshold=0.5):
    load_od_model()
    import torchvision.transforms.functional as F
    
    tensor_img = F.to_tensor(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        predictions = od_model(tensor_img)[0]
        
    boxes = predictions['boxes'].cpu().numpy()
    labels = predictions['labels'].cpu().numpy()
    scores = predictions['scores'].cpu().numpy()
    
    detections = []
    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue
            
        class_name = COCO_INSTANCE_CATEGORY_NAMES[label] if label < len(COCO_INSTANCE_CATEGORY_NAMES) else f"N/A({label})"
        
        detections.append({
            "class_index": int(label),
            "class_name": class_name,
            "score": float(score),
            "bbox": [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
        })
        
    return detections


# ==========================================
# 6. 얼굴 인식 및 비교 (Face Recognition)
# ==========================================
def compare_faces(img1_path: str, img2_path: str):
    # DeepFace는 내부적으로 모델을 lazy load하고 캐싱하므로 초기화 함수를 별도로 부를 필요 없이 verify를 호출합니다.
    from deepface import DeepFace
    
    # distance_metric="cosine", model_name="Facenet"
    print(f"[Inference] Recognizing faces using DeepFace...")
    result = DeepFace.verify(
        img1_path=img1_path, 
        img2_path=img2_path, 
        model_name="Facenet",
        distance_metric="cosine",
        enforce_detection=True
    )
    
    distance = float(result["distance"])
    similarity = 1.0 - distance
    threshold = float(result["threshold"])
    is_same = bool(result["verified"])
    
    return {
        "is_same": is_same,
        "similarity": similarity,
        "distance": distance,
        "threshold": threshold,
        "model": result.get("model", "Facenet")
    }

