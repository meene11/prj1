import argparse
import urllib.request
import os
import cv2
from ultralytics import YOLO

def download_sample_image(save_path='sample_person.jpg'):
    # 사람 여러 명이 등장하는 샘플 이미지(버스 정류장)
    url = "https://ultralytics.com/images/bus.jpg" 
    print(f"샘플 이미지 다운로드 중: {url}...")
    try:
        import requests
        response = requests.get(url, verify=False)
        response.raise_for_status()
        with open(save_path, 'wb') as f:
            f.write(response.content)
        print("샘플 이미지 다운로드 완료.")
    except Exception as e:
        print(f"다운로드 실패: {e}")
    return save_path

def main():
    parser = argparse.ArgumentParser(description="YOLOv8-pose 가벼운 모델 테스트")
    parser.add_argument('--image', type=str, default=None, help='테스트할 이미지 파일 경로 (입력하지 않으면 자동 다운로드)')
    args = parser.parse_args()

    image_path = args.image

    # 이미지가 입력되지 않거나 파일이 존재하지 않는 경우 기본 이미지 사용
    if image_path is None or not os.path.exists(image_path):
        print("입력된 이미지가 없거나 경로를 찾을 수 없습니다. 기본 이미지를 사용합니다.")
        image_path = download_sample_image()

    print(f"사용할 이미지 경로: {image_path}")

    # YOLOv8 Pose Estimation (초경량 모델: yolov8n-pose.pt)
    # 처음 실행 시 모델 가중치 파일(yolov8n-pose.pt)을 자동으로 다운로드합니다.
    print("YOLOv8 포즈 추정 모델을 로딩합니다...")
    model = YOLO('yolov8n-pose.pt')

    # 포즈 추론 (Inference)
    print("추론을 시작합니다...")
    results = model(image_path)
    
    # 여러 이미지 중 첫 번째 결과만 가져옴
    result = results[0]

    # 관절과 뼈대가 그려진 시각화 이미지 (numpy array 형태)
    annotated_image = result.plot()

    # OpenCV를 활용해 윈도우 창으로 화면에 결과 띄우기
    cv2.imshow("Pose Estimation Result", annotated_image)
    print("\n[완료] 결과 창이 띄워졌습니다!")
    print("창을 닫으려면 이미지 창을 선택하고 아무 키나 누르세요.")
    
    cv2.waitKey(0) # 키 입력 대기
    cv2.destroyAllWindows()

    # 파일로도 결과물 저장
    output_filename = 'result_pose.jpg'
    cv2.imwrite(output_filename, annotated_image)
    print(f"시각화 결과 이미지가 같은 폴더에 '{output_filename}' 이름으로 저장되었습니다.")

if __name__ == "__main__":
    main()
