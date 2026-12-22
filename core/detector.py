"""YOLO 모델을 호출해 인물의 상자·관절 또는 가판대·결제기 상자를 얻는다. 처리 해상도와 검출 신뢰도를 입력으로 받고, 이후 추적과 규칙이
읽을 수 있는 형식으로 결과를 정리한다.
"""

from collections import deque
from contextlib import ExitStack, contextmanager
from copy import copy
from functools import partial
from os import getenv
from threading import BoundedSemaphore, Condition, Lock, get_ident

from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG_DICT
import numpy as np
import torch


class MetalSubmissionQueue:
    """포즈와 나머지 검출기의 제출 차례를 번갈아 주고 각 종류 안에서는 도착 순서를 지킨다."""

    def __init__(self):
        self.ready = Condition()
        self.owner = None
        self.poses = deque()
        self.others = deque()
        self.last_pose = False

    def _next(self):
        # 두 종류가 모두 밀렸을 때에만 직전 제출 종류가 우선순위에 영향을 준다.
        # 포즈가 계속 들어와도 손에 든 상품을 확인할 기회를 남겨 둔다.
        if self.poses and (not self.others or not self.last_pose):
            return self.poses[0]
        return self.others[0] if self.others else None

    @contextmanager
    def turn(self, *, pose=False):
        thread = get_ident()
        with self.ready:
            # 최초 예열은 predict_yolo 안에서 다시 metal_forward를 호출할 수 있다.
            # 이미 차례를 얻은 스레드는 자기 자신을 기다리지 않는다.
            nested = self.owner == thread
            if not nested:
                line = self.poses if pose else self.others
                ticket = object()
                line.append(ticket)
                try:
                    self.ready.wait_for(lambda: self.owner is None and self._next() is ticket)
                except BaseException:
                    # 기다리던 요청이 취소되면 대기표도 제거한다. 맨 앞에 주인 없는 표가 남으면
                    # 이후 요청이 제출 차례를 얻을 수 없으므로 다음 대기자도 깨운다.
                    line.remove(ticket)
                    self.ready.notify_all()
                    raise
                line.popleft()
                self.owner = thread
                self.last_pose = pose
        try:
            yield
        finally:
            if not nested:
                with self.ready:
                    self.owner = None
                    self.ready.notify_all()


_metal_submissions = MetalSubmissionQueue()


def _metal_slot_limit():
    """워커 시작 시에만 읽는다. 제한을 켜면 GPU 입력부터 CPU 복사 완료까지 슬롯을 유지한다."""
    value = getenv("CCTV_MPS_MAX_INFLIGHT", "")
    # 2개는 메모리 절감, 3개는 대기 완화를 비교한 설정이다. 기본 실행에서는
    # 4채널 검출률을 유지하도록 별도 제한 없이 기존 제출 순서만 적용한다.
    return BoundedSemaphore(int(value)) if value in ("2", "3") else None


_metal_slots = _metal_slot_limit()


def _reuse_metal_weights(wrapper):
    """추론 전용 워커에서 예열된 FP32 모델과 중복되는 CPU 가중치 참조만 해제한다."""
    predictor = wrapper.predictor
    if not getattr(predictor, "done_warmup", False):
        return
    # 일부 Ultralytics 버전은 setup_model에서 모델을 복사한 뒤 새 사본만
    # GPU로 옮긴다. 다른 백엔드나 모델 구조라면 기존 소유 관계를 유지한다.
    backend = getattr(getattr(predictor, "model", None), "backend", None)
    loaded = getattr(backend, "model", None)
    original = getattr(wrapper, "model", None)
    if (not isinstance(original, torch.nn.Module) or type(loaded) is not type(original)
            or loaded is original or loaded.training):
        return
    source = next(original.parameters(), None)
    target = next(loaded.parameters(), None)
    if (source is None or source.device.type != "cpu" or target is None
            or target.device.type != "mps" or target.dtype != torch.float32):
        return
    # 현재 예측기는 그대로 두고 상위 래퍼도 같은 모델을 가리키게 한다.
    # 체크포인트의 경로·설정과 디스크 파일은 유지한다.
    wrapper.model = loaded
    checkpoint = getattr(wrapper, "ckpt", None)
    if isinstance(checkpoint, dict):
        wrapper.ckpt = {key: value for key, value in checkpoint.items() if value is not original}


def predict_yolo(model, images, *, device, **options):
    """공유 검출기의 입력 설정을 보호하고, Metal에서는 GPU 실행만 직렬화한다."""
    if str(device).partition(":")[0] != "mps":
        return model.predict(images, device=device, **options)
    model_guard = vars(model).get("_cctv_predict_lock")
    if model_guard is None:
        with _metal_submissions.turn():
            return model.predict(images, device=device, **options)
    with model_guard:
        predictor = model.predictor
        array_source = isinstance(images, np.ndarray) or (
            isinstance(images, list) and all(isinstance(item, np.ndarray) for item in images)
        )
        # 예열이 끝난 배열 입력은 내부 metal_forward가 제출 순서를 관리한다.
        # 바깥에서 한 번 더 차례를 잡으면 CPU 전처리와 후처리까지 다른 채널이 기다리게 된다.
        if getattr(predictor, "_cctv_metal_forward", False) and predictor.done_warmup and array_source:
            return model.predict(images, device=device, **options)
        # 첫 초기화와 워밍업에는 Ultralytics가 별도로 GPU를 사용한다.
        with _metal_submissions.turn():
            results = model.predict(images, device=device, **options)
        if predictor is not model.predictor:
            _reuse_metal_weights(model)
        return results


# 레터박스와 BGR→RGB 변환 후 채널 우선 배열을 만들어 모델 정밀도에 맞춰 정규화한다.
def prepare_metal_images(predictor, images):
    prepared = predictor.pre_transform(images)
    # BGR 묶음을 따로 쌓지 않고 최종 FP32 버퍼에 각 영역을 바로 복사한다.
    # 크기가 다른 입력도 기존 pre_transform에서 같은 크기로 패딩된 상태다.
    height, width = prepared[0].shape[:2]
    rgb = np.empty((len(prepared), 3, height, width), dtype=np.float32)
    for target, image in zip(rgb, prepared):
        target[:] = image[..., ::-1].transpose(2, 0, 1)
    del prepared
    rgb /= np.float32(255)
    if predictor.model.fp16:
        rgb = rgb.astype(np.float16)
    return torch.from_numpy(rgb)


# 공유 가중치 접근과 결과 복사 요청까지만 직렬화한다. CPU 후처리는 복사 완료 뒤 시작한다.
def metal_forward(inference, tensor, device, *args, **kwargs):
    predictor = getattr(inference, "__self__", None)
    pose = getattr(getattr(predictor, "args", None), "task", None) == "pose"
    # 예열은 이미 제출 차례를 가진 채 진입할 수 있어 항상 차례를 먼저 얻는다.
    # 결과를 기다리는 동안 차례는 넘기고 슬롯만 유지한다. 복사 실패나
    # CPU 반환 경로에서도 ExitStack이 슬롯을 반납한다.
    with ExitStack() as pending:
        with _metal_submissions.turn(pose=pose):
            if _metal_slots is not None:
                pending.enter_context(_metal_slots)
            # 직전 채널의 GPU 실행을 입력 복사 단계에서 기다리지 않는다. 입력 텐서는
            # 아래 완료 이벤트를 확인할 때까지 함수 인자로 보관된다.
            raw = inference(tensor.to(device, non_blocking=True), *args, **kwargs)
            output = raw[0] if isinstance(raw, (list, tuple)) and raw else raw
            if not isinstance(output, torch.Tensor):
                return raw
            if output.device.type != "mps" or not hasattr(torch.mps, "Event"):
                return output.cpu()
            ready = torch.mps.Event()
            result = output.to("cpu", non_blocking=True)
            # 복사 요청 뒤에 완료 지점을 기록한다. 아래 synchronize가 끝난 뒤에야
            # CPU가 result의 값을 읽을 수 있어 다른 채널의 제출과 결과 사용을 분리할 수 있다.
            ready.record()
            # 대기 중에는 YOLO의 중간 특징 맵을 보관하지 않는다.
            del raw, output
        # 해당 결과 직후의 이벤트만 기다려 다른 채널의 명령 제출까지 막지 않는다.
        ready.synchronize()
    return result


@torch.inference_mode()
def predict_metal_detection(model, crops, *, conf, imgsz, classes=None):
    """고정 설정의 실시간 검출에서 CPU 전처리와 후처리를 카메라별로 진행한다."""
    from ultralytics.models.yolo.detect import DetectionPredictor

    guard = vars(model).get("_cctv_predict_lock")
    predictor = None
    if guard is not None:
        with guard:
            shared = model.predictor
            if (type(shared) is DetectionPredictor and getattr(shared, "_cctv_metal_forward", False)
                    and shared.done_warmup and not shared.source_type.tensor
                    and not getattr(shared.model, "end2end", False)
                    and shared.args.conf == conf and shared.args.imgsz == imgsz
                    and shared.args.classes == classes
                    and not (shared.args.augment or shared.args.embed or shared.args.visualize
                             or getattr(shared.args, "tile", False))):
                predictor = copy(shared)
                predictor.args = copy(shared.args)
    if predictor is None:
        options = {} if classes is None else {"classes": classes}
        return predict_yolo(model, crops, imgsz=imgsz, conf=conf, device="mps", verbose=False, **options)

    # 공유 예측기의 배치와 인자에는 손대지 않고, GPU 구간에서만 가중치 접근을 직렬화한다.
    # 가방 예열은 정사각형 입력을 강제한다. 실제 검출은 Model.predict의 기본값처럼
    # 영역 크기가 같으면 직사각형 패딩을 허용한다. 공유 예측기의 설정은 유지한다.
    predictor.args.rect = True
    paths = [f"image{index}.jpg" for index in range(len(crops))]
    predictor.batch = (paths, crops, [""] * len(crops))
    pixels = prepare_metal_images(predictor, crops)
    inference = type(predictor).inference.__get__(predictor)
    predictions = _forward_views(inference, pixels, predictor.device, predictor._cctv_sequential_views)
    results = predictor.postprocess(predictions, pixels, crops)
    finalize = getattr(predictor, "finalize_results", None)
    return results if finalize is None else finalize(results)


def _forward_views(inference, tensor, device, sequential_views, *args, **kwargs):
    if sequential_views and len(tensor) > 1:
        # 가방 검출은 원래 묶음 그대로 패딩·좌표 변환·NMS를 수행하되 GPU에는 한 장씩 올린다.
        # 여러 480 입력의 첫 합성곱이 Metal의 대형 힙을 할당하는 것을 피한다.
        # metal_forward가 각 명령을 제출할 때만 잠근다. 복사를 기다리는 동안 다른
        # 카메라의 포즈가 진입할 수 있게 바깥에서 같은 잠금을 중첩하지 않는다.
        for index, view in enumerate(tensor.split(1)):
            output = metal_forward(inference, view, device, *args, **kwargs)
            # 같은 크기로 패딩된 가방 영역은 출력 모양도 같다. 결과를 순서대로
            # 채워 마지막에 전체 출력을 다시 합칠 때의 이중 할당을 피한다.
            if index == 0:
                outputs = output.new_empty((len(tensor), *output.shape[1:]))
            outputs[index].copy_(output[0])
            del output
        return outputs
    return metal_forward(inference, tensor, device, *args, **kwargs)


def configure_metal_predictor(predictor, *, sequential_views=False):
    if predictor.device.type != "mps" or getattr(predictor, "_cctv_metal_forward", False):
        return
    original_preprocess = predictor.preprocess
    original_inference = predictor.inference
    # 워커는 첫 프레임 전에 같은 입력으로 실제 예측을 실행한다. 일반 PyTorch
    # 모델에 한해서만 Ultralytics의 추가 더미 추론과 GPU 임의 상자 NMS를
    # 생략한다. 실시간 경로의 NMS는 CPU에서 실행하므로 GPU 예열이 필요 없다.
    backend = getattr(predictor, "model", None)
    if (getattr(backend, "format", None) == "pt" and not getattr(backend, "fp16", True)
            and not getattr(backend, "end2end", True)
            and getattr(getattr(predictor, "args", None), "task", None) in ("pose", "detect")):
        predictor.done_warmup = True

    def preprocess(images):
        if not predictor.done_warmup or not isinstance(images, list):
            return original_preprocess(images)
        # 각 모델의 레터박스와 RGB 변환을 GPU 대기 구간 앞에서 끝낸다.
        return prepare_metal_images(predictor, images)

    def inference(tensor, *args, **kwargs):
        return _forward_views(original_inference, tensor, predictor.device, sequential_views, *args, **kwargs)

    predictor.preprocess = preprocess
    predictor.inference = inference
    predictor._cctv_sequential_views = sequential_views
    predictor._cctv_metal_forward = True


def enable_metal_pipeline(model, *, sequential_views=False):
    model._cctv_predict_lock = Lock()
    model.add_callback("on_predict_start", partial(configure_metal_predictor, sequential_views=sequential_views))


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

    # 워밍업된 실시간 포즈 모델에서 카메라별 CPU 전처리와 NMS를 겹쳐 수행한다.
    @torch.inference_mode()
    def detect_live(self, frame: np.ndarray) -> list[dict]:
        guard = vars(self.model).get("_cctv_predict_lock")
        if guard is None:
            return self.detect(frame)
        with guard:
            # 공유 예측기의 설정을 읽는 동안만 모델 잠금을 잡는다. 기존 입력과 같은 설정일 때만 복사해서 쓴다.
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
        # 공유 인스턴스에 붙인 래퍼 대신 사본에 연결된 원래 메서드를 호출해 입력 설정을 분리한다.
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

    # 단일 실시간 추론과 배치 추론이 같은 상자·관절 변환 경로를 사용한다.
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
