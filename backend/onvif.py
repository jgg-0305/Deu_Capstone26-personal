"""허용된 단일 카메라에서 ONVIF 프로필과 RTSP 주소를 조회한다."""

from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha1
from secrets import token_bytes
from threading import BoundedSemaphore
from time import monotonic
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

import requests
from fastapi import HTTPException
from requests.auth import HTTPDigestAuth

from backend.live import public_rtsp_url
from backend.rtsp_shared import video_available
from backend.rtsp_registration import authenticated_url, camera_ports, direct_url

DEVICE = "http://www.onvif.org/ver10/device/wsdl"
MEDIA = "http://www.onvif.org/ver10/media/wsdl"
MEDIA2 = "http://www.onvif.org/ver20/media/wsdl"
WSSE = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"
WSU = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd"
WSS = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss"
SLOTS = BoundedSemaphore(4)
MAX_XML = 256 * 1024


class OnvifError(Exception):
    """카메라 응답을 사용자에게 표시할 오류로 변환한다."""


def soap(session, endpoint, namespace, action, body, login, password, deadline):
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    nonce = token_bytes(20)
    digest = b64encode(sha1(nonce + created.encode() + password.encode()).digest()).decode()
    xml = f"""<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:t="{namespace}"
                xmlns:tt="http://www.onvif.org/ver10/schema" xmlns:wsse="{WSSE}" xmlns:wsu="{WSU}">
      <s:Header><wsse:Security s:mustUnderstand="1"><wsse:UsernameToken>
      <wsse:Username>{escape(login)}</wsse:Username>
      <wsse:Password Type="{WSS}-username-token-profile-1.0#PasswordDigest">{digest}</wsse:Password>
      <wsse:Nonce EncodingType="{WSS}-soap-message-security-1.0#Base64Binary">{b64encode(nonce).decode()}</wsse:Nonce>
      <wsu:Created>{created}</wsu:Created></wsse:UsernameToken></wsse:Security></s:Header>
      <s:Body>{body}</s:Body></s:Envelope>"""
    headers = {"Content-Type": f'application/soap+xml; charset=utf-8; action="{namespace}/{action}"'}
    try:
        # SOAP 헤더에 인증 정보를 넣어 먼저 요청한다. 장비가 401 응답에서 HTTP Digest를
        # 명시적으로 요구한 경우에만 HTTP 인증을 추가해 한 번 더 요청한다.
        for auth in (None, HTTPDigestAuth(login, password)):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise OnvifError("ONVIF 응답 시간이 초과됐습니다.")
            with session.post(endpoint, data=xml.encode(), headers=headers, auth=auth,
                              timeout=(min(1.5, remaining), min(3, remaining)),
                              allow_redirects=False, stream=True) as response:
                if response.status_code == 401:
                    if auth is None and "digest" in response.headers.get("WWW-Authenticate", "").lower():
                        continue
                    raise OnvifError("ONVIF 계정 인증을 확인하세요.")
                content = bytearray()
                for chunk in response.iter_content(4096):
                    content.extend(chunk)
                    if len(content) > MAX_XML or monotonic() > deadline:
                        raise OnvifError("ONVIF 응답 크기 또는 시간 제한을 초과했습니다.")
                text = content.decode("utf-8-sig")
                if "<!DOCTYPE" in text.upper() or "<!ENTITY" in text.upper():
                    raise OnvifError("지원하지 않는 ONVIF 응답입니다.")
                root = ET.fromstring(text)
                if response.status_code == 403 or (root.find(".//{*}Fault") is not None and "NotAuthorized" in text):
                    raise OnvifError("ONVIF 계정 인증을 확인하세요.")
                if response.ok and root.find(f".//{{{namespace}}}{action}Response") is not None:
                    return root
                raise OnvifError("ONVIF 서비스가 해당 요청에 응답하지 않았습니다.")
    except (requests.RequestException, UnicodeError, ET.ParseError):
        raise OnvifError("ONVIF 서비스에 연결할 수 없습니다.") from None


def media_services(root):
    for service in root.findall(".//{*}Service"):
        yield service.findtext("{*}Namespace"), service.findtext("{*}XAddr")


def checked_service(value, address, ports):
    try:
        # 카메라가 알려 준 미디어 서비스 주소도 외부 입력이다. 계정 정보를 보내기 전에
        # 처음 조회한 IP와 허용 포트에 속하는지 확인한다.
        url = urlsplit(value or "")
        port = url.port or (443 if url.scheme == "https" else 80)
        if (url.scheme in {"http", "https"} and url.hostname == str(address) and port in ports
                and url.username is None and not url.query and not url.fragment
                and url.path.startswith("/") and "\\" not in value
                and not any(char.isspace() or ord(char) < 32 for char in value)):
            return value
    except ValueError:
        pass
    return None


def discover(session, address, ports, service_port, login, password, selected):
    # 각 포트와 서비스 조회에 같은 마감 시각을 넘긴다. 실패할 때마다 처음부터
    # 대기 시간을 다시 부여하면 응답이 없는 카메라가 검색 자리를 오래 점유한다.
    deadline = monotonic() + 12
    host = f"[{address}]" if address.version == 6 else str(address)
    errors = []
    for port in (service_port,) if service_port else ports:
        scheme = "https" if port == 443 else "http"
        endpoint = f"{scheme}://{host}:{port}/onvif/device_service"
        args = login, password, deadline
        try:
            services = list(media_services(soap(session, endpoint, DEVICE, "GetServices",
                "<t:GetServices><t:IncludeCapability>false</t:IncludeCapability></t:GetServices>", *args)))
        except OnvifError as error:
            errors.append(str(error))
            services = []
        # 서비스 목록에 미디어 항목을 싣지 않는 장비에서는 기능 조회 응답에서 주소를 찾는다.
        if not any(ns in {MEDIA, MEDIA2} for ns, _ in services):
            try:
                caps = soap(session, endpoint, DEVICE, "GetCapabilities",
                    "<t:GetCapabilities><t:Category>Media</t:Category></t:GetCapabilities>", *args)
                services.append((MEDIA, caps.findtext(".//{*}Media/{*}XAddr")))
            except OnvifError as error:
                errors.append(str(error))
        for ns, url in services:
            endpoint = checked_service(url, address, ports)
            if ns not in {MEDIA, MEDIA2} or not endpoint:
                continue
            try:
                root = soap(session, endpoint, ns, "GetProfiles", "<t:GetProfiles/>", *args)
                streams = []
                for profile in root.findall(".//{*}Profiles")[:32]:
                    token = profile.get("token", "")
                    if not token or len(token) > 256 or (selected and selected != (ns, token)):
                        continue
                    name = (profile.findtext("{*}Name") or token)[:120]
                    resolution = profile.find(".//{*}Resolution")
                    width = resolution.findtext("{*}Width") if resolution is not None else None
                    height = resolution.findtext("{*}Height") if resolution is not None else None
                    # 검색 단계에서는 이름과 해상도, 선택용 토큰만 돌려준다. 등록 단계에서는
                    # 서버가 다시 조회한 프로필 중 서비스와 토큰이 모두 일치한 항목의 URI를 요청한다.
                    if selected:
                        if ns == MEDIA2:
                            setup = "<t:Protocol>RTSP</t:Protocol>"
                        else:
                            setup = ("<t:StreamSetup><tt:Stream>RTP-Unicast</tt:Stream>"
                                     "<tt:Transport><tt:Protocol>RTSP</tt:Protocol></tt:Transport></t:StreamSetup>")
                        response = soap(session, endpoint, ns, "GetStreamUri",
                            f"<t:GetStreamUri>{setup}<t:ProfileToken>{escape(token)}</t:ProfileToken></t:GetStreamUri>", *args)
                        return response.findtext(".//{*}Uri") or ""
                    streams.append({"service": "media2" if ns == MEDIA2 else "media", "token": token,
                                    "name": name, "width": width, "height": height})
                if streams:
                    return streams
            except OnvifError as error:
                errors.append(str(error))
    if "ONVIF 계정 인증을 확인하세요." in errors:
        raise OnvifError("ONVIF 계정 인증을 확인하세요.")
    if errors and all(error == "ONVIF 서비스에 연결할 수 없습니다." for error in errors):
        raise OnvifError("카메라 ONVIF 서비스에 연결할 수 없습니다. IP, 네트워크와 서비스 포트를 확인하세요.")
    if selected:
        raise OnvifError("선택한 ONVIF 스트림 주소를 가져오지 못했습니다. 다시 검색하세요.")
    raise OnvifError("ONVIF 영상 프로필을 찾지 못했습니다. ONVIF 활성화와 서비스 포트를 확인하세요.")


def camera_stream(address, port, login, password, selection=None):
    ports = camera_ports("CCTV_ONVIF_PORTS", "80,2020,443")
    if len(ports) > 8:
        raise HTTPException(503, "ONVIF 허용 포트는 최대 8개로 설정하세요.")
    if port and port not in ports:
        raise HTTPException(403, "서버에서 허용한 ONVIF 서비스 포트를 사용하세요.")
    if not SLOTS.acquire(blocking=False):
        raise HTTPException(503, "다른 카메라 연결을 확인 중입니다. 잠시 뒤 다시 시도하세요.")
    try:
        with requests.Session() as session:
            session.trust_env = False
            result = discover(session, address, ports, port, login, password, selection)
        if selection is None:
            return result
        # ONVIF 서비스와 실제 영상 포트는 다를 수 있다. 반환된 RTSP 주소의 허용 포트와
        # IP를 다시 검사하고 첫 프레임까지 받아야 카메라 등록에 사용할 수 있다.
        public = public_rtsp_url(result)
        if direct_url(public).hostname != str(address):
            raise HTTPException(422, "ONVIF가 요청한 카메라와 다른 IP의 영상 주소를 반환했습니다.")
        if video_available(authenticated_url(public, login, password)):
            return public
        raise HTTPException(422, "ONVIF 경로를 찾았지만 RTSP 첫 프레임을 받지 못했습니다. 영상 계정과 스트림 상태를 확인하세요.")
    except OnvifError as error:
        raise HTTPException(422, str(error)) from None
    finally:
        SLOTS.release()
