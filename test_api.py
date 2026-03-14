import requests
import json
import os

BASE_URL = "http://127.0.0.1:8000"

def test_api():
    print("--- 딥러닝 API 서버 테스트 시작 ---\n")

    # 1. 서버 Health Check (Root)
    try:
        res = requests.get(f"{BASE_URL}/")
        print("[Root API - Health Check]")
        print(f"Status: {res.status_code}")
        print(f"Response: {res.json()}\n")
    except requests.exceptions.ConnectionError:
        print("서버에 연결할 수 없습니다. FastAPI 서버가 실행 중인지 확인하세요.")
        print("명령어: uvicorn main:app --reload")
        return

    # 샘플 이미지 존재 여부 확인 (없으면 테스트 실패)
    test_img = "test_image.jpg"
    pose_img = "sample_person.jpg"
    ocr_img = "korean_sample.png"
    od_img = "od_test_image.jpg"
    face1 = "obama1.jpg"
    face2 = "obama2.jpg"

    files_to_check = [test_img, pose_img, ocr_img, od_img, face1, face2]
    missing_files = [f for f in files_to_check if not os.path.exists(f)]
    
    if len(missing_files) > 0:
        print(f"테스트 이미지가 부족합니다. {missing_files} 파일이 필요합니다.")
        return

    # 2. 모델 추론 API 테스트
    print("-" * 50)
    
    # Classification
    print("[1] 이미지 분류 (Classification) POST /api/v1/classification")
    with open(test_img, 'rb') as f:
        res = requests.post(f"{BASE_URL}/api/v1/classification", files={"file": f})
        print(f"Status: {res.status_code}")
        print(json.dumps(res.json(), indent=2, ensure_ascii=False)[:300] + "...\n")

    # Pose Estimation
    print("[2] 포즈 추정 (Pose Estimation) POST /api/v1/pose-estimation")
    with open(pose_img, 'rb') as f:
        res = requests.post(f"{BASE_URL}/api/v1/pose-estimation", files={"file": f})
        print(f"Status: {res.status_code}")
        print(json.dumps(res.json(), indent=2, ensure_ascii=False)[:300] + "...\n")

    # OCR
    print("[3] 광학 문자 인식 (OCR) POST /api/v1/ocr")
    with open(ocr_img, 'rb') as f:
        res = requests.post(f"{BASE_URL}/api/v1/ocr", files={"file": f})
        print(f"Status: {res.status_code}")
        print(json.dumps(res.json(), indent=2, ensure_ascii=False)[:300] + "...\n")

    # Object Detection
    print("[4] 객체 탐지 (Object Detection) POST /api/v1/object-detection")
    with open(od_img, 'rb') as f:
        res = requests.post(f"{BASE_URL}/api/v1/object-detection", files={"file": f})
        print(f"Status: {res.status_code}")
        print(json.dumps(res.json(), indent=2, ensure_ascii=False)[:300] + "...\n")

    # Face Recognition
    print("[5] 얼굴 인식 및 비교 (Face Recognition) POST /api/v1/face-recognition")
    with open(face1, 'rb') as f1, open(face2, 'rb') as f2:
        res = requests.post(f"{BASE_URL}/api/v1/face-recognition", files={"file1": f1, "file2": f2})
        print(f"Status: {res.status_code}")
        print(json.dumps(res.json(), indent=2, ensure_ascii=False) + "\n")

    print("\n--- 딥러닝 API 서버 테스트 완료 ---")

if __name__ == "__main__":
    test_api()
