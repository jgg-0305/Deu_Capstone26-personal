# 사건 JPEG와 공개 이미지 주소를 검증한다. 사건 ID와 기한을 서버 비밀키로 서명하고, 조회 시 같은 서명을 다시 계산해 비교한다.
# 사진의 보관 기한보다 긴 링크를 발급하지 않는다.
"""카카오톡 카드가 읽을 수 있는 단기 사건 이미지 URL을 만든다."""

import base64
import binascii
import hmac
from ipaddress import ip_address
import os
import time
from urllib.parse import urlencode, urlsplit

IMAGE_LIMIT = 192 * 1024
# 전송 전에는 3바이트가 4문자로 바뀌는 Base64의 패딩까지 계산하고,
# 디코딩한 뒤에는 실제 JPEG 바이트 수를 기준으로 다시 제한한다.
IMAGE_BASE64_LIMIT = 4 * ((IMAGE_LIMIT + 2) // 3)
URL_TTL = 3600


def decode_jpeg(value):
    try:
        data = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error):
        raise ValueError("사진 인코딩이 올바르지 않습니다.") from None
    if not 4 <= len(data) <= IMAGE_LIMIT or not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        raise ValueError("지원되는 크기의 JPEG 사진이 아닙니다.")
    return data


def settings():
    base = os.getenv("CCTV_KAKAO_IMAGE_BASE_URL", "").strip().rstrip("/")
    secret = os.getenv("CCTV_KAKAO_IMAGE_SECRET", "").strip()
    if not base or len(secret) < 32:
        return None
    try:
        parts = urlsplit(base)
        host = parts.hostname
        if (parts.scheme != "https" or not host or parts.username is not None
                or parts.path or parts.query or parts.fragment or "." not in host
                or host.endswith((".localhost", ".local", ".internal"))):
            return None
        try:
            address = ip_address(host)
        except ValueError:
            pass
        else:
            if not address.is_global:
                return None
    except ValueError:
        return None
    return base, secret.encode()


def signature(secret, event_id, expires):
    return hmac.digest(secret, f"kakao-event-image:v1:{event_id}:{expires}".encode(), "sha256").hex()


def signed_url(event_id, stored_until):
    config = settings()
    if config is None or stored_until is None:
        return None
    base, secret = config
    now = int(time.time())
    # 알림이 늦게 전송되면 사진의 남은 보관 시간이 짧을 수 있다. 두 기한 중
    # 빠른 시각을 서명에 넣고 보관 기한이 지났다면 사건 사진 링크를 생략한다.
    expires = min(int(stored_until.timestamp()), now + URL_TTL)
    if expires <= now:
        return None
    query = urlencode({"expires": expires, "sig": signature(secret, event_id, expires)})
    return f"{base}/kakao/event-images/{event_id}.jpg?{query}"


def valid_signature(event_id, expires, sig):
    config = settings()
    now = int(time.time())
    return (config is not None and now < expires <= now + URL_TTL
            and hmac.compare_digest(signature(config[1], event_id, expires).encode(), sig.encode()))
