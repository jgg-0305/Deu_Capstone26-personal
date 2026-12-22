# 브라우저에 RTSP 영상을 JPEG 스트림으로 전달한다. 서버에서 허용한 계정과 주소를 대조하고 TCP로 소스를 열며, 동시 중계 개수를
# 제한한다.
"""허용된 IP 카메라를 브라우저용 JPEG 스트림으로 중계한다."""

from ipaddress import ip_address
import json
import os
from threading import BoundedSemaphore
from time import monotonic
from urllib.parse import urlsplit, urlunsplit

import anyio
from fastapi import HTTPException

from backend.rtsp_protocol import HEADER
from backend.rtsp_shared import sources

SLOTS = BoundedSemaphore(8)
BOUNDARY = "cctv-frame"


def public_rtsp_url(value, *, configured=False):
    try:
        if any(char.isspace() or ord(char) < 32 or char in "#\\" for char in value):
            raise ValueError
        parts = urlsplit(value)
        if parts.scheme != "rtsp" or "%" in (parts.hostname or ""):
            raise ValueError
        if not configured and "@" in parts.netloc:
            raise ValueError
        if parts.netloc.count("@") > 1:
            raise ValueError
        address = ip_address(parts.hostname)
        if address.is_multicast or address.is_unspecified or address.is_link_local:
            raise ValueError
        port = parts.port if parts.port is not None else 554
        if not 1 <= port <= 65535:
            raise ValueError
        host = f"[{address}]" if address.version == 6 else str(address)
        return urlunsplit(("rtsp", f"{host}:{port}", parts.path or "/", parts.query, ""))
    except ValueError:
        raise HTTPException(422, "인증 정보를 제외한 RTSP 주소(IP, 포트, 경로)를 입력하세요.") from None


def require_rtsp_user(username):
    # 회원가입 계정에 서버 내부 네트워크 접근을 자동으로 허용하지 않는다.
    accounts = os.getenv("CCTV_RTSP_USERS", "").split(",")
    if username not in {account.strip() for account in accounts if account.strip()}:
        raise HTTPException(403, "이 계정에 RTSP 사용 권한이 없습니다. 서버 설정을 확인하세요.")


def allowed_cameras(username):
    require_rtsp_user(username)
    try:
        urls = json.loads(os.getenv("CCTV_RTSP_URLS", "[]"))
        if not isinstance(urls, list) or not all(isinstance(url, str) for url in urls):
            raise ValueError
        allowed = {public_rtsp_url(url, configured=True): url for url in urls}
        if len(allowed) != len(urls):
            raise ValueError
    except (HTTPException, ValueError):
        raise HTTPException(503, "서버의 RTSP 설정을 확인하세요.") from None
    return allowed


def registered_camera_url(username, value):
    # IP만 입력하면 서버가 승인한 스트림 중 주소가 하나로 결정될 때 연결한다.
    allowed = allowed_cameras(username)
    try:
        host = str(ip_address(value))
    except ValueError:
        public_url = public_rtsp_url(value)
        if public_url in allowed:
            return public_url
    else:
        matches = [url for url in allowed if urlsplit(url).hostname == host]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise HTTPException(422, "같은 IP에 여러 스트림이 등록되어 있습니다. 전체 RTSP 주소를 입력하세요.")
    raise HTTPException(422, "서버에 등록된 카메라 IP 또는 RTSP 주소를 입력하세요.")


def resolve_camera(username, public_url):
    allowed = allowed_cameras(username)
    if public_url not in allowed:
        raise HTTPException(422, "서버에서 허용한 RTSP 주소를 입력하세요.")
    return allowed[public_url]


async def frames(url, authorized):
    # 브라우저 쪽 동시 보기 한도를 유지하고, 원본 JPEG는 같은 프레임에서 재사용한다.
    if not SLOTS.acquire(blocking=False):
        return
    source = None
    try:
        with anyio.CancelScope(shield=True):
            source = await anyio.to_thread.run_sync(sources.acquire, url)
        checked = started = monotonic()
        sequence = 0
        while not source.stopped.is_set():
            # 장시간 열린 영상 요청에도 로그아웃이나 카메라 삭제를 반영한다. 모든 프레임마다
            # DB를 확인하는 부담을 줄이기 위해 일정 간격으로 접근 권한을 다시 조회한다.
            if monotonic() - checked >= 10:
                if not await anyio.to_thread.run_sync(authorized):
                    return
                checked = monotonic()
            frame = await anyio.to_thread.run_sync(source.next_frame, sequence)
            if frame is None:
                # 처음부터 한 장도 받지 못했을 때만 연결 대기를 끝낸다. 재생 중 잠깐 끊기면
                # 같은 수신기가 다시 연결될 때까지 다음 시퀀스를 기다린다.
                if sequence == 0 and monotonic() - started >= 12:
                    return
                continue
            sequence = frame.sequence
            data = await anyio.to_thread.run_sync(frame.jpeg)
            if data:
                yield (f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(data)}\r\n\r\n"
                       .encode("ascii") + data + b"\r\n")
    finally:
        if source is not None:
            sources.release(source)
        SLOTS.release()


async def analysis_frames(url, *, planar=False):
    source = None
    try:
        with anyio.CancelScope(shield=True):
            source = await anyio.to_thread.run_sync(sources.acquire, url)
        sequence = 0
        while not source.stopped.is_set():
            frame = await anyio.to_thread.run_sync(source.next_analysis_frame, sequence)
            if frame is None:
                # 프레임이 들어오지 않아도 연결을 유지해 워커의 임대 갱신을 기다린다.
                yield HEADER.pack(0, 0, 0., 0, 0)
                continue
            sequence = frame.sequence
            # YUV 헤더와 영상 평면을 분리해 전송한다. TCP 연결에서는 수신측이 전체 크기만큼 읽어 재조립한다.
            if planar:
                parts = await anyio.to_thread.run_sync(frame.analysis_parts)
            else:
                parts = (await anyio.to_thread.run_sync(frame.raw),)
            # 한 프레임의 모든 조각을 합친 길이를 보낸다. 각 yield와 워커의 읽기 경계가
            # 달라도 워커는 이 길이만큼 읽고 나서 다음 프레임 헤더로 넘어간다.
            yield HEADER.pack(sum(map(len, parts)), frame.generation, frame.pts, frame.image.width, frame.image.height)
            for part in parts:
                yield part
            # 전송이 끝난 YUV 평면과 원본을 다음 분석 슬롯까지 잡아 두지 않는다.
            del part, parts, frame
    finally:
        if source is not None:
            sources.release(source)
