"""YOLO 모델을 호출해 인물의 상자·관절 또는 가판대·결제기 상자를 얻는다. 처리 해상도와 검출 신뢰도를 입력으로 받고, 이후 추적과 규칙이
읽을 수 있는 형식으로 결과를 정리한다.
"""

from copy import copy
from threading import Lock, RLock

from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT
import numpy as np
import torch


_metal_predict_lock = RLock()


def predict_yolo(model, images, *, device, **options):
    """공유 검출기의 입력 설정을 보호하고, Metal에서는 GPU 실행만 직렬화한다."""
    if str(device).partition(":")[0] != "mps":
        return model.predict(images, device=device, **options)
    model_guard = vars(model).get("_cctv_predict_lock")
    if model_guard is None:
        with _metal_predict_lock:
            return model.predict(images, device=device, **options)
    with model_guard:
        predictor = model.predictor
        array_source = isinstance(images, np.ndarray) or (
            isinstance(images, list) and all(isinstance(item, np.ndarray) for item in images)
        )
        if getattr(predictor, "_cctv_metal_forward", False) and predictor.done_warmup and array_source:
            return model.predict(images, device=device, **options)
        # 첫 초기화와 워밍업에는 Ultralytics가 별도로 GPU를 사용한다.
        with _metal_predict_lock:
            return model.predict(images, device=device, **options)


def prepare_metal_images(predictor, images):
    prepared = predictor.pre_transform(images)
    bgr = prepared[0][None] if len(prepared) == 1 else np.stack(prepared)
    rgb = np.ascontiguousarray(bgr[..., ::-1].transpose(0, 3, 1, 2), dtype=np.float32)
    rgb /= np.float32(255)
    if predictor.model.fp16:
        rgb = rgb.astype(np.float16)
    return torch.from_numpy(rgb)


def metal_forward(inference, tensor, device, *args, **kwargs):
    with _metal_predict_lock:
        raw = inference(tensor.to(device), *args, **kwargs)
        # CPU로 결과를 복사할 때 GPU 실행이 완료된다. NMS는 잠금을 해제한 뒤 실행한다.
        output = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
        return output.cpu() if isinstance(output, torch.Tensor) else raw


def configure_metal_predictor(predictor):
    if predictor.device.type != "mps" or getattr(predictor, "_cctv_metal_forward", False):
        return
    original_preprocess = predictor.preprocess
    original_inference = predictor.inference

    def preprocess(images):
        if not predictor.done_warmup or not isinstance(images, list):
            return original_preprocess(images)
        # 각 모델의 레터박스와 RGB 변환을 GPU 대기 구간 앞에서 끝낸다.
        return prepare_metal_images(predictor, images)

    def inference(tensor, *args, **kwargs):
        return metal_forward(original_inference, tensor, predictor.device, *args, **kwargs)

    predictor.preprocess = preprocess
    predictor.inference = inference
    predictor._cctv_metal_forward = True


def enable_metal_pipeline(model):
    model._cctv_predict_lock = Lock()
    model.add_callback("on_predict_start", configure_metal_predictor)


def fp16_predict_options():
    return {"quantize": "fp16"} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


def use_cpu_postprocessing_on_metal(predictor):
    """Metal 예측 텐서를 한 번 옮겨 기존 NMS와 좌표 변환을 CPU에서 실행한다."""
    if predictor.device.type != "mps" or getattr(predictor, "_cctv_cpu_postprocess", False):
        return
    original = predictor.postprocess

    def postprocess(predictions, image_tensor, original_images, **kwargs):
        # YOLO의 검출·포즈 NMS는 튜플 결과에서 첫 예측 텐서를 사용한다.
        output = predictions[0] if isinstance(predictions, (list, tuple)) and predictions else predictions
        if isinstance(output, torch.Tensor):
            predictions = output.cpu()
        return original(predictions, image_tensor, original_images, **kwargs)

    predictor.postprocess = postprocess
    predictor._cctv_cpu_postprocess = True


def detection_rows(results):
    """같은 추론 묶음의 박스를 한 번 전송하고 각 입력 영상의 결과 순서로 나눈다."""
    boxes = [result.boxes.data for result in results]
    if not boxes:
        return []
    rows = torch.cat(boxes).cpu().tolist()
    start = 0
    grouped = []
    for group in boxes:
        end = start + len(group)
        grouped.append(rows[start:end])
        start = end
    return grouped


class HumanDetector:
    """YOLO11 기반 인간 감지기. 포즈 모델이면 키포인트도 함께 반환.

    경량화 옵션:
      - imgsz   : 추론 입력 해상도 (작을수록 빠름, 기본 640)
      - half    : CUDA 사용 시 FP16 추론 (속도 향상, GPU 전용)
    """

    def __init__(self, model_path: str = "yolo11n-pose.pt", conf_threshold: float = 0.5,
                 imgsz: int = 640, half: bool | None = None):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = int(imgsz)
        # 포즈 모델 여부 — task 속성으로 판별
        self.is_pose = getattr(self.model, "task", None) == "pose"

        # half(FP16)는 CUDA 에서만 의미가 있다. None 이면 자동 결정.
        cuda = torch.cuda.is_available()
        self.device = 0 if cuda else "cpu"
        self.half = (cuda if half is None else (half and cuda))

    def set_confidence(self, value: float):
        self.conf_threshold = value

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        검출 결과 사전의 목록을 반환한다.
          { 'bbox': [x1,y1,x2,y2], 'conf': float, 'keypoints': np.ndarray | None }
        관절 좌표는 관절당 (x, y, 신뢰도)로 구성된다. 포즈 모델에서만 반환한다.
        """
        return self.detect_batch([frame])[0]

    @torch.inference_mode()
    def detect_live(self, frame: np.ndarray) -> list[dict]:
        guard = vars(self.model).get("_cctv_predict_lock")
        if guard is None:
            return self.detect(frame)
        with guard:
            shared = self.model.predictor
            if (getattr(shared, "_cctv_metal_forward", False) and shared.done_warmup
                    and self.is_pose and not shared.source_type.tensor
                    and not getattr(shared.model, "end2end", False)
                    and shared.args.conf == self.conf_threshold and shared.args.imgsz == self.imgsz
                    and not (shared.args.augment or shared.args.embed or shared.args.visualize
                             or getattr(shared.args, "tile", False))):
                predictor = copy(shared)
                predictor.args = copy(shared.args)
            else:
                predictor = None
        if predictor is None:
            return self.detect(frame)

        # 다른 카메라와 공유하는 것은 가중치와 Metal 실행 잠금뿐이다.
        images = [frame]
        predictor.batch = (["image0.jpg"], images, [""])
        pixels = prepare_metal_images(predictor, images)
        inference = type(predictor).inference.__get__(predictor)
        predictions = metal_forward(inference, pixels, predictor.device)
        results = predictor.postprocess(predictions, pixels, images)
        finalize = getattr(predictor, "finalize_results", None)
        if finalize is not None:
            results = finalize(results)
        if len(results) != 1:
            raise RuntimeError("포즈 추론의 입력 프레임 수와 결과 수가 다릅니다.")
        return self._people(results)[0]

    def detect_batch(self, frames, *, confidence=None, resolution=None):
        kwargs = dict(conf=self.conf_threshold if confidence is None else confidence,
                      imgsz=self.imgsz if resolution is None else resolution,
                      device=self.device, verbose=False)
        if self.half:
            kwargs.update(fp16_predict_options())
        if not self.is_pose:
            kwargs["classes"] = [0]  # 포즈 모델은 person 전용이라 classes 불필요

        results = predict_yolo(self.model, frames, **kwargs)
        if len(results) != len(frames):
            raise RuntimeError("포즈 추론의 입력 프레임 수와 결과 수가 다릅니다.")
        return self._people(results)

    @staticmethod
    def _people(results):
        output = []
        for r, boxes in zip(results, detection_rows(results)):
            points = r.keypoints.data.cpu().numpy() if r.keypoints is not None else ()
            output.append([
                {"bbox": list(map(int, (x1, y1, x2, y2))), "conf": conf,
                 "keypoints": points[i] if i < len(points) else None}
                for i, (x1, y1, x2, y2, conf, _) in enumerate(boxes)
            ])
        return output


class ObjectDetector:
    """매장 정적 객체 감지기 — 커스텀 학습 모델(model/objects.pt) 래퍼.

    클래스: 0 = stand(물품 가판대) / 1 = pos(결제기). 정적 구조물이라 추적 없이 박스만 반환.
    구버전 단일 클래스(stand) 모델도 로드 가능 — names 로 클래스명을 판별한다.
    """

    def __init__(self, model_path: str, conf_threshold: float = 0.35,
                 imgsz: int = 640, half: bool | None = None):
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.imgsz = int(imgsz)
        self.names = self.model.names  # 클래스 번호별 이름
        cuda = torch.cuda.is_available()
        self.device = 0 if cuda else "cpu"
        self.half = (cuda if half is None else (half and cuda))

    def detect(self, frame: np.ndarray) -> list[dict]:
        """반환 형식: { 'bbox':[x1,y1,x2,y2], 'conf':float, 'cls':int, 'name':str }."""
        precision = fp16_predict_options() if self.half else {}
        results = predict_yolo(self.model, frame, conf=self.conf_threshold, imgsz=self.imgsz,
                               device=self.device, verbose=False, **precision)
        out = []
        for r in results:
            for x1, y1, x2, y2, conf, cls in r.boxes.data.cpu().tolist():
                cls = int(cls)
                out.append({
                    "bbox": list(map(int, (x1, y1, x2, y2))),
                    "conf": conf,
                    "cls": cls,
                    "name": str(self.names.get(cls, cls)),
                })
        return out


# 구버전 호환 별칭 (단일 클래스 stand 모델)
StandDetector = ObjectDetector
