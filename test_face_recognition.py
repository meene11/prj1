import argparse
import os
import sys
import urllib.request
from deepface import DeepFace

if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
import urllib.request
from deepface import DeepFace

def download_image(url, filename):
    if not os.path.exists(filename):
        print(f"[{filename}] 다운로드 중...")
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
        with urllib.request.urlopen(req) as response, open(filename, 'wb') as out_file:
            out_file.write(response.read())
        print(f"[{filename}] 다운로드 완료.")
    else:
        print(f"[{filename}] 이미 존재합니다.")

def setup_sample_images():
    # 샘플 이미지 URL (널리 쓰이는 face_recognition 라이브러리 테스트용 이미지)
    images = {
        "obama1.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama.jpg",
        "obama2.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama2.jpg",
        "biden.jpg": "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/biden.jpg"
    }
    
    for filename, url in images.items():
        download_image(url, filename)

def main():
    parser = argparse.ArgumentParser(description="두 이미지의 얼굴을 비교하여 동일 인물인지 확인합니다.")
    parser.add_argument("--img1", type=str, help="첫 번째 이미지 경로 (지정하지 않으면 샘플 이미지 사용)")
    parser.add_argument("--img2", type=str, help="두 번째 이미지 경로 (지정하지 않으면 샘플 이미지 사용)")
    parser.add_argument("--threshold", type=float, default=0.40, help="유사도 임계값 (기본값: 0.40, Facenet)")
    parser.add_argument("--model", type=str, default="Facenet", help="사용할 얼굴 인식 모델 (기본값: Facenet)")
    
    args = parser.parse_args()
    
    # 이미지가 지정되지 않은 경우 샘플 이미지 다운로드 및 설정
    if not args.img1 or not args.img2:
        print("이미지 경로가 모두 입력되지 않았습니다. 기본 샘플 이미지를 다운로드하여 테스트를 진행합니다.")
        setup_sample_images()
        
        # 첫 번째 테스트: 동일 인물
        print("\n" + "="*50)
        print("[테스트 1] 동일 인물 (오바마 1 vs 오바마 2)")
        compare_faces("obama1.jpg", "obama2.jpg", args.threshold, args.model)
        
        # 두 번째 테스트: 다른 인물
        print("\n" + "="*50)
        print("[테스트 2] 다른 인물 (오바마 vs 바이든)")
        compare_faces("obama1.jpg", "biden.jpg", args.threshold, args.model)
        
        return

    # 사용자가 직접 이미지를 입력한 경우
    print("\n" + "="*50)
    print(f"[사용자 이미지 테스트] {args.img1} vs {args.img2}")
    compare_faces(args.img1, args.img2, args.threshold, args.model)

def compare_faces(img1_path, img2_path, threshold, model_name):
    try:
        # DeepFace.verify() 호출로 두 얼굴 비교
        print(f"모델 '{model_name}'(으)로 이미지를 비교 중입니다...")
        result = DeepFace.verify(img1_path=img1_path, 
                                 img2_path=img2_path, 
                                 model_name=model_name,
                                 distance_metric="cosine",
                                 enforce_detection=True) # 얼굴이 검출되지 않으면 예외 발생
        
        # distance (0에 가까울수록 같음)를 유사도(Similarity, 1에 가까울수록 같음)로 변환
        distance = result["distance"]
        similarity = 1 - distance
        
        # 임계값 넘는지 확인
        is_same = similarity >= threshold
        
        print("\n[비결과 요약]")
        print(f" - 계산된 유사도: {similarity:.4f} (거리: {distance:.4f})")
        print(f" - 판별 기준 임계값: {threshold}")
        print(f" - 동일 인물 여부: {'예 (True)' if is_same else '아니오 (False)'}")
        
    except ValueError as e:
        safe_msg = str(e).encode('cp949', errors='ignore').decode('cp949')
        print(f"\n[오류] 이미지 처리 중 문제가 발생했습니다: {safe_msg}")
        print("이미지에서 얼굴을 찾지 못한 경우일 수 있습니다.")
    except Exception as e:
        safe_msg = str(e).encode('cp949', errors='ignore').decode('cp949')
        print(f"\n[알 수 없는 오류] {safe_msg}")

if __name__ == "__main__":
    main()
