import json
import os

# 대표적인 견종 데이터베이스 (ImageNet 라벨 기반 매핑)
# 성격(temperament)과 주의해야 할 질병(health_watch) 정보 포함
DOG_BREED_INFO = {
    "Golden Retriever": {
        "ko_name": "골든 리트리버",
        "temperament": "친절하고 신뢰할 수 있으며 지능적입니다. '천사견'으로 불리며 사람을 매우 잘 따릅니다.",
        "health_watch": "고관절 이형성증, 외이도염(귀가 덮여있어 습함), 비만 주의.",
        "traits": ["#온순함", "#지능적", "#친화력갑"]
    },
    "German Shepherd": {
        "ko_name": "저먼 셰퍼드",
        "temperament": "자신감 있고 용감하며 영리합니다. 충성심이 매우 강해 경찰견이나 구조견으로 많이 활동합니다.",
        "health_watch": "퇴행성 골수염, 팔꿈치 및 골반 이형성증, 고창증(위확장).",
        "traits": ["#용감함", "#영리함", "#충성심"]
    },
    "Beagle": {
        "ko_name": "비글",
        "temperament": "호기심이 많고 에너지가 넘치며 사교적입니다. 후각이 뛰어나며 하울링이 있을 수 있습니다.",
        "health_watch": "추간판 탈출증(허리 디스크), 간질, 체중 조절 필수.",
        "traits": ["#에너지뿜뿜", "#사교적", "#호기심"]
    },
    "Poodle": {
        "ko_name": "푸들",
        "temperament": "매우 영리하고 활동적이며 우아합니다. 털 빠짐이 적어 실내에서 키우기 가장 좋은 견종 중 하나입니다.",
        "health_watch": "슬개골 탈구, 백내장, 쿠싱 증후군.",
        "traits": ["#천재견", "#털안빠짐", "#우아함"]
    },
    "Chihuahua": {
        "ko_name": "치와와",
        "temperament": "용감하고 활기차며 자존심이 강합니다. 작지만 겁이 없고 주인에 대한 소유욕이 강할 수 있습니다.",
        "health_watch": "슬개골 탈구, 기관허탈, 저혈당증.",
        "traits": ["#작지만매움", "#충성심", "#활기참"]
    },
    "Cocker Spaniel": {
        "ko_name": "코커 스패니얼",
        "temperament": "애교가 많고 명랑하며 활동적입니다. 부드러운 성격으로 가족과 함께하는 것을 좋아합니다.",
        "health_watch": "진행성 망막 위축증, 외이도염, 심장 질환.",
        "traits": ["#애교쟁이", "#명랑함", "#귀염둥이"]
    },
    "Doberman": {
        "ko_name": "도베르만",
        "temperament": "경계심이 강하고 지능적이며 용감합니다. 체계적인 훈련 시 최고의 반려견이자 보호자가 됩니다.",
        "health_watch": "심근병증(DCM), 폰 빌레브란트병(혈액 응고 장애), 경추 불안정증.",
        "traits": ["#보디가드", "#스마트", "#강렬한카리스마"]
    },
    "Siberian Husky": {
        "ko_name": "시베리안 허스키",
        "temperament": "외모와 달리 유순하고 장난기가 많으며 사교적입니다. 독립심이 강하고 활동량이 매우 많습니다.",
        "health_watch": "포도막염, 백내장, 엉덩이 이형성증.",
        "traits": ["#눈스테틱", "#에너자이저", "#장난꾸러기"]
    },
    "Pug": {
        "ko_name": "퍼그",
        "temperament": "조용하고 느긋하며 애정이 넘칩니다. 사람의 관심을 받는 것을 매우 좋아하며 유머러스한 표정이 특징입니다.",
        "health_watch": "단두종 증후군(호흡기 문제), 안구 탈출, 피부 주름 염증.",
        "traits": ["#느긋함", "#사랑둥이", "#귀여운얼굴"]
    },
    "Welsh Corgi": {
        "ko_name": "웰시 코기",
        "temperament": "다리는 짧지만 매우 활동적이고 대범합니다. 똑똑하며 농장에서 소를 몰던 기질이 있어 자신감이 넘칩니다.",
        "health_watch": "추간판 탈출증(허리/디스크), 퇴행성 골수염, 비만 극도로 주의.",
        "traits": ["#식빵엉덩이", "#자신감", "#똑똑함"]
    },
    "Maltese": {
        "ko_name": "말티즈",
        "temperament": "활달하고 응석 부리는 것을 좋아하며 사람을 잘 따릅니다. 작고 하얀 털이 특징인 국민 강아지입니다.",
        "health_watch": "심장 판막 질환, 슬개골 탈구, 유루증(눈물 자국).",
        "traits": ["#참지않는말티즈", "#국민강아지", "#애교많음"]
    }
}

# 보조: ImageNet 라벨 이름을 위 데이터베이스 키와 매칭하기 위한 유틸
def normalize_breed_name(label: str):
    # ImageNet 라벨은 'golden retriever' 또는 'Golden Retriever' 등일 수 있음
    label = label.lower().replace("_", " ")
    for breed in DOG_BREED_INFO.keys():
        if breed.lower() in label:
            return breed
    return None

def get_dog_info(label: str):
    breed = normalize_breed_name(label)
    if breed:
        info = DOG_BREED_INFO[breed]
        return {
            "breed": breed,
            "ko_name": info["ko_name"],
            "temperament": info["temperament"],
            "health_watch": info["health_watch"],
            "traits": info["traits"]
        }
    return {
        "breed": label.replace("_", " ").title(),
        "ko_name": "알 수 없는 품종",
        "temperament": "이 품종에 대한 상세 성격 정보가 아직 업데이트되지 않았습니다.",
        "health_watch": "일반적인 반려견 건강 관리(정기 검진, 예방 접종)를 권장합니다.",
        "traits": ["#신규품종", "#조사중"]
    }

