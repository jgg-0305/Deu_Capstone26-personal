"""Mac과 Windows의 분석 워커에서 공통으로 사용하는 상품·가방 가중치 경로."""

import os

from backend.behavior_upload import MODEL_DIR
from backend.samples import ROOT


BAG_MODEL_PATH = MODEL_DIR / "yolo11s-bag.pt"
DEFAULT_ARTICLE_MODEL_PATH = ROOT / "model" / "article-occlusion-expanded.pt"


def article_model_path():
    """환경 변수, 배포 기본 모델, 이전 설치 파일 순서로 상품 가중치를 찾는다."""
    configured = os.getenv("CCTV_ARTICLE_MODEL", "").strip()
    candidates = (ROOT / configured,) if configured else (
        DEFAULT_ARTICLE_MODEL_PATH, MODEL_DIR / "article.pt", MODEL_DIR / "article-item.pt",
    )
    return next((path for path in candidates if path.is_file()), None)
