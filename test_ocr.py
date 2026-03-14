import os
import ssl
# 전역적으로 SSL 인증서 검증 무시 (EasyOCR 내부 다운로드 에러 방지)
ssl._create_default_https_context = ssl._create_unverified_context

import urllib.request
import easyocr
from PIL import Image, ImageDraw, ImageFont

def download_file(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        # Add user-agent to avoid 403 Forbidden on some downloads
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        # SSL 인증서 검증 무시
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        
        with urllib.request.urlopen(req, context=ctx) as response, open(filename, 'wb') as out_file:
            data = response.read()
            out_file.write(data)
        print("Download complete.")

def main():
    # 1. 샘플 이미지 및 한글 폰트 다운로드
    # EasyOCR 공식 저장소의 한국어 샘플 이미지 사용
    image_url = "https://raw.githubusercontent.com/JaidedAI/EasyOCR/master/examples/korean.png"
    font_url = "https://github.com/google/fonts/raw/main/ofl/nanumgothic/NanumGothic-Regular.ttf"
    
    image_path = "korean_sample.png"
    font_path = "NanumGothic.ttf"
    
    download_file(image_url, image_path)
    download_file(font_url, font_path)
    
    # 2. EasyOCR 리더 초기화 (한국어, 영어 지원)
    print("EasyOCR 모델 로딩 중 (최초 실행 시 모델 다운로드에 시간이 걸릴 수 있습니다)...")
    reader = easyocr.Reader(['ko', 'en'], gpu=True) # GPU 사용 시도
    
    # 3. OCR 수행
    print("OCR 분석 수행 중...")
    results = reader.readtext(image_path)
    
    # 4. 결과 시각화 준비 (한글 지원을 위해 PIL 사용)
    print("결과 시각화 중...")
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    
    try:
        font = ImageFont.truetype(font_path, 20)
    except IOError:
        font = ImageFont.load_default()
        print("한글 폰트 로드 실패. 기본 폰트를 사용합니다.")

    # 5. 인식된 텍스트 및 바운딩 박스 그리기
    for (bbox, text, prob) in results:
        print(f"인식된 텍스트: '{text}' (신뢰도: {prob:.4f})")
        
        # 바운딩 박스 좌표 추출
        tl = tuple(map(int, bbox[0])) # Top-Left
        tr = tuple(map(int, bbox[1])) # Top-Right
        br = tuple(map(int, bbox[2])) # Bottom-Right
        bl = tuple(map(int, bbox[3])) # Bottom-Left
        
        # 빨간색으로 바운딩 박스 그리기
        draw.polygon([tl, tr, br, bl], outline="red", width=2)
        
        # 파란색으로 텍스트 그리기 (텍스트 배경 가독성을 위해 위치 살짝 위로 이동)
        text_position = (tl[0], max(0, tl[1] - 25))
        draw.text(text_position, text, font=font, fill="blue")
        
    # 6. 결과 저장
    output_path = "ocr_result.png"
    image.save(output_path)
    print(f"시각화 결과가 {output_path}에 저장되었습니다.")

if __name__ == "__main__":
    main()
