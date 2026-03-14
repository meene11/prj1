from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import uvicorn
import io
from PIL import Image
import os
import shutil

# 추론 함수들 import (나중에 services/inference.py 에서 구현 예정)
from services.inference import (
    predict_classification,
    predict_pose_estimation,
    predict_ocr,
    predict_object_detection,
    compare_faces
)
from services.fitness import analyze_squat_form
from services.fitness_viz import draw_fitness_results
from services.dog_breed import get_dog_info

app = FastAPI(
    title="Deep Learning Models API",
    description="5가지 딥러닝 모델 (이미지 분류, 포즈 추정, OCR, 객체 탐지, 얼굴 인식)을 제공하는 통합 API 서버",
    version="1.0.0"
)

# 정적 파일 및 템플릿 설정
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# 온메모리 이미지 읽기 유틸리티
async def read_image(file: UploadFile) -> Image.Image:
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        return image
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"이미지 포맷 오류: {str(e)}")

# 임시 파일 저장 유틸리티 (DeepFace 등 파일 경로가 필요한 모델용)
def save_tmp_file(file: UploadFile, filename: str) -> str:
    path = f"tmp_{filename}"
    with open(path, "wb") as buffer:
        file.file.seek(0)
        shutil.copyfileobj(file.file, buffer)
    return path


@app.get("/")
def read_root():
    return {"message": "Welcome to Deep Learning API Server. Go to /docs for Swagger UI"}


@app.post("/api/v1/classification", summary="이미지 분류 (MobileNetV3)")
async def classify_image(file: UploadFile = File(...)):
    """
    이미지를 업로드하면 MobileNetV3-Small 모델을 통해 Top-5 클래스를 분류합니다.
    """
    image = await read_image(file)
    result = predict_classification(image)
    return JSONResponse(content={"predictions": result})


@app.post("/api/v1/pose-estimation", summary="포즈 추정 (YOLOv8-pose)")
async def estimate_pose(file: UploadFile = File(...)):
    """
    이미지를 업로드하면 YOLOv8 모델을 사용하여 사람의 관절(Keypoints)을 추정합니다.
    """
    try:
        # yolo 모델은 내부적으로 numpy 또는 파일 경로를 받지만, PIL도 지원합니다.
        image = await read_image(file)
        result = predict_pose_estimation(image)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/ocr", summary="광학 문자 인식 (EasyOCR)")
async def ocr(file: UploadFile = File(...)):
    """
    이미지를 업로드하면 EasyOCR을 사용하여 한글/영문 텍스트를 추출합니다.
    """
    image = await read_image(file)
    result = predict_ocr(image)
    return JSONResponse(content={"texts": result})


@app.post("/api/v1/object-detection", summary="객체 탐지 (Faster R-CNN)")
async def detect_objects(file: UploadFile = File(...)):
    """
    이미지를 업로드하면 Faster R-CNN 모델을 사용하여 객체의 바운딩 박스와 클래스를 반환합니다.
    """
    image = await read_image(file)
    result = predict_object_detection(image)
    return JSONResponse(content={"detections": result})


@app.post("/api/v1/face-recognition", summary="얼굴 비교 (DeepFace)")
async def recognize_face(
    file1: UploadFile = File(...), 
    file2: UploadFile = File(...)
):
    """
    두 개의 얼굴 이미지를 업로드하여 동일 인물인지 비교합니다.
    """
    # DeepFace는 파일 경로를 입력으로 받는 것이 안정적이므로 임시 저장
    img1_path = save_tmp_file(file1, file1.filename)
    img2_path = save_tmp_file(file2, file2.filename)
    
    try:
        result = compare_faces(img1_path, img2_path)
    except ValueError as e:
        # 얼굴을 찾지 못한 경우 등
        result = {"error": str(e), "is_same": False}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # 사용 후 임시 파일 삭제
        if os.path.exists(img1_path): os.remove(img1_path)
        if os.path.exists(img2_path): os.remove(img2_path)

    return JSONResponse(content=result)

@app.post("/api/v1/fitness/analyze-squat", summary="AI 스쿼트 자세 분석")
async def analyze_squat(file: UploadFile = File(...)):
    """
    스쿼트 측면 사진을 업로드하면 자세를 정밀 분석하여 피드백을 제공합니다.
    """
    image = await read_image(file)
    # 1. 포즈 추정 (관절 좌표 추출)
    pose_result = predict_pose_estimation(image)
    if not pose_result["persons"]:
        return JSONResponse(content={"status": "Error", "feedback": ["사람을 찾을 수 없습니다."]})
    
    analysis = analyze_squat_form(pose_result["persons"][0]["keypoints"])
    return JSONResponse(content=analysis)

# ===============================================
# 견종 판별 API 및 전용 라우터
# ===============================================
@app.get("/frontend/dog-id", summary="AI 견종 백과 페이지")
async def dog_id_get(request: Request):
    return templates.TemplateResponse("dog_id.html", {"request": request, "result": None})

@app.post("/frontend/dog-id", summary="견종 판별 및 정보 반환")
async def dog_id_post(request: Request, file: UploadFile = File(...)):
    import uuid
    try:
        image = await read_image(file)
        # 1. 이미지 분류 (상위 1위 결과 가져오기)
        clf_results = predict_classification(image)
        if not clf_results:
            raise HTTPException(status_code=500, detail="분석 결과가 없습니다.")
            
        top_result = clf_results[0]
        
        # 2. 견종별 상세 정보(성격, 유전병 등) 매핑
        dog_info = get_dog_info(top_result["label"])
        
        # 3. 업로드 이미지 static에 임시 저장 (결과 화면에서 보여주기 위함)
        temp_name = f"dog_{uuid.uuid4().hex[:8]}.jpg"
        image.save(os.path.join("static", temp_name))
        
        result_data = {
            "label": top_result["label"],
            "confidence": top_result["probability"],
            "info": dog_info,
            "temp_img": temp_name
        }
        
        return templates.TemplateResponse("dog_id.html", {
            "request": request, 
            "result": result_data
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




# ===============================================
# 프론트엔드 라우터 (Jinja2 Templates)
# ===============================================
from services.visualization import draw_bounding_boxes_and_save

@app.get("/frontend/od", summary="객체 탐지 시각화 프론트엔드 페이지")
async def od_frontend_get(request: Request):
    return templates.TemplateResponse("od.html", {"request": request, "result_image": None})

@app.post("/frontend/od", summary="객체 탐지 추론 및 시각화 반환")
async def od_frontend_post(request: Request, file: UploadFile = File(...)):
    try:
        image = await read_image(file)
        detections = predict_object_detection(image)
        result_filename = draw_bounding_boxes_and_save(image, detections, output_dir="static")
        return templates.TemplateResponse("od.html", {
            "request": request, 
            "result_image": result_filename,
            "detections": detections
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/frontend/fitness", summary="홈트레이닝 프론트엔드")
async def fitness_get(request: Request):
    return templates.TemplateResponse("fitness.html", {"request": request, "analysis": None})

@app.post("/frontend/fitness", summary="홈트레이닝 분석 결과 확인")
async def fitness_post(request: Request, file: UploadFile = File(...)):
    try:
        image = await read_image(file)
        # 1. 포즈 추정 및 분석
        pose_result = predict_pose_estimation(image)
        if not pose_result["persons"]:
            return templates.TemplateResponse("fitness.html", {
                "request": request, 
                "analysis": {"status": "Error", "feedback": ["영상에서 사람을 감지하지 못했습니다. 전신이 나오도록 촬영해주세요."]}
            })
        
        person = pose_result["persons"][0]
        analysis = analyze_squat_form(person["keypoints"])
        
        # 2. 시각화 이미지 생성
        result_filename = draw_fitness_results(image, person, analysis, output_dir="static")
        
        return templates.TemplateResponse("fitness.html", {
            "request": request, 
            "analysis": analysis,
            "result_image": result_filename
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
