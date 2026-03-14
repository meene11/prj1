import uuid
import os
from PIL import Image, ImageDraw, ImageFont

def draw_fitness_results(image: Image.Image, person: dict, analysis: dict, output_dir="static") -> str:
    """
    이미지에 분석된 자세 정보(스켈레톤 및 경고)를 그려 저장합니다.
    """
    viz_img = image.copy()
    draw = ImageDraw.Draw(viz_img)
    kpts = person["keypoints"]
    issues = analysis.get("issues", [])
    
    # 1. 스켈레톤 그리기 (간단히 선 연결)
    # COCO Keypoints Pair (5-7, 7-9, 11-13, 13-15 등)
    # 주요 분석 부위만 강조
    def draw_bone(p1_idx, p2_idx, color="green", width=4):
        p1 = kpts[p1_idx]
        p2 = kpts[p2_idx]
        if p1['confidence'] > 0.5 and p2['confidence'] > 0.5:
            draw.line([(p1['x'], p1['y']), (p2['x'], p2['y'])], fill=color, width=width)

    # 기본 뼈대 (초록색)
    # 상체
    draw_bone(5, 11) # 어깨-골반
    draw_bone(11, 13) # 골반-무릎
    draw_bone(13, 15) # 무릎-발목
    
    # 문제 부위 강조 (빨간색)
    if "back" in issues:
        draw_bone(5, 11, color="red", width=8)
    if "knee" in issues:
        draw_bone(13, 15, color="red", width=8)
    if "depth" in issues:
        draw_bone(11, 13, color="red", width=8)

    # 2. 결과 텍스트 오버레이
    # 상단에 점수와 상태 표시
    status_color = "red" if analysis["status"] != "Good" else "green"
    text = f"Result: {analysis['status']} | Score: {analysis['score']}"
    draw.text((20, 20), text, fill=status_color)
    
    # 고유 파일명 생성
    filename = f"fitness_{uuid.uuid4().hex[:8]}.jpg"
    filepath = os.path.join(output_dir, filename)
    
    viz_img.save(filepath)
    return filename
