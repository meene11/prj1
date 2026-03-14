import math

def calculate_angle(a, b, c):
    """세 점 a, b, c 사이의 각도를 계산합니다 (b가 중심)."""
    ang = math.degrees(math.atan2(c[1]-b[1], c[0]-b[0]) - math.atan2(a[1]-b[1], a[0]-b[0]))
    return abs(ang) + 360 if ang < 0 else ang

def analyze_squat_form(keypoints):
    """
    YOLOv8-pose 키포인트를 입력받아 스쿼트 자세를 분석합니다.
    keypoints: List of dictionaries with 'x', 'y', 'confidence'
    """
    # 키포인트 인덱스 (COCO 기준: 5: 어깨, 11: 골반, 13: 무릎, 15: 발목)
    # 측면 사진 기준 (왼쪽이거나 오른쪽인 경우가 많음)
    
    # 신뢰도가 더 높은 쪽(왼쪽/오른쪽)의 좌표를 사용
    l_shoulder, r_shoulder = keypoints[5], keypoints[6]
    l_hip, r_hip = keypoints[11], keypoints[12]
    l_knee, r_knee = keypoints[13], keypoints[14]
    l_ankle, r_ankle = keypoints[15], keypoints[16]
    
    # 더 잘 보이는 쪽 선택
    if l_hip['confidence'] > r_hip['confidence']:
        shoulder, hip, knee, ankle = l_shoulder, l_hip, l_knee, l_ankle
    else:
        shoulder, hip, knee, ankle = r_shoulder, r_hip, r_knee, r_ankle

    feedback = []
    issues = []
    score = 100

    # 1. 신뢰도 체크
    if hip['confidence'] < 0.3 or knee['confidence'] < 0.3:
        return {"status": "Error", "score": 0, "feedback": ["신체 부위가 명확히 보이지 않습니다. 측면 전신이 잘 보이게 찍어주세요."], "issues": ["low_confidence"]}

    # 2. 허리 각도 분석 (어깨-골반-무릎)
    back_angle = calculate_angle((shoulder['x'], shoulder['y']), (hip['x'], hip['y']), (knee['x'], knee['y']))
    # 보정: 180도에 가까울수록 일직선. 스쿼트 시 약간 굽을 수 있으나 과하면 문제.
    if back_angle < 150:
        feedback.append("허리가 과하게 굽어 있습니다. 허리를 곧게 펴주세요.")
        issues.append("back")
        score -= 20

    # 3. 무릎 돌출 분석 (무릎 vs 발목/발가락 X좌표)
    # 측면에서 무릎이 발끝보다 많이 나갔는지 간단히 체크
    knee_toe_diff = knee['x'] - ankle['x']
    # 방향에 따라 다를 수 있으므로 절대값 보다는 상대적 거리나 각도 고려 필요하나 MVP이므로 단순 거리로 예시설정
    # 실제 상용에서는 발가락(toe) 좌표(포함안됨) 대신 발목 기준으로 임계값 설정
    if abs(knee_toe_diff) > 50: # 50px 이상 차이날 때 (해상도에 따라 조절 필요)
        feedback.append("무릎이 발끝보다 너무 앞으로 나와 있습니다. 엉덩이를 더 뒤로 빼세요.")
        issues.append("knee")
        score -= 15

    # 4. 깊이 분석 (골반 vs 무릎 높이)
    depth_diff = knee['y'] - hip['y']
    if depth_diff < 0: # 골반이 무릎보다 높음
        feedback.append("조금 더 깊게 앉으세요. 골반이 무릎 높이까지 내려와야 합니다.")
        issues.append("depth")
        score -= 15
    elif depth_diff < 20:
        feedback.append("좋은 깊이입니다! 하지만 조금 더 낮출 수 있습니다.")
        score -= 5

    if score > 90:
        feedback.append("완벽한 자세입니다! 유지하세요.")
    
    status = "Good" if score >= 80 else "Warning"
    if score < 60: status = "Poor"

    return {
        "status": status,
        "score": max(0, score),
        "feedback": feedback,
        "issues": issues,
        "angles": {"back_angle": round(back_angle, 1)}
    }
