import uuid
import os
from PIL import Image, ImageDraw, ImageFont

def draw_bounding_boxes_and_save(image: Image.Image, detections: list, output_dir="static") -> str:
    """
    이미지에 바운딩 박스를 그리고 지정된 디렉토리에 고유한 이름으로 저장한 뒤 파일명을 반환합니다.
    """
    # 원본 이미지를 변경하지 않기 위해 복사
    viz_img = image.copy()
    draw = ImageDraw.Draw(viz_img)
    
    for det in detections:
        bbox = det["bbox"] # [x1, y1, x2, y2]
        label = det["class_name"]
        score = det["score"]
        
        # 빨간색 테두리로 박스 그리기
        draw.rectangle(bbox, outline="red", width=3)
        
        # 라벨 및 신뢰도 점수 텍스트 그리기
        text = f"{label} ({score:.2f})"
        
        # 텍스트 백그라운드 그리기위해 위치와 크기 계산
        # 그냥 간단히 박스 상단 위에 출력
        text_position = (bbox[0], max(0, bbox[1] - 15))
        draw.text(text_position, text, fill="red")
        
    # 고유 파일명 생성
    filename = f"result_{uuid.uuid4().hex[:8]}.jpg"
    filepath = os.path.join(output_dir, filename)
    
    viz_img.save(filepath)
    return filename
