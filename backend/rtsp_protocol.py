"""카메라 공유 수신기와 워커 사이의 내부 BGR 또는 YUV420P 프레임 형식."""

from struct import Struct

HEADER = Struct("!IIdHH")  # 바이트 수, 연결 세대, 소스 시각(ms), 너비, 높이
PLANAR_HEADER = Struct("!BB")  # 색 공간, 색 범위
PLANAR_HEADER_NAME = "X-CCTV-Frame-Format"
PLANAR_FORMAT = "yuv420p"
MAX_PIXELS = 4096 * 2304
ANALYSIS_FPS = 3


# YUV420P의 Y 평면은 원본 크기이고 U와 V는 각각 1/4 크기다.
# 가로·세로가 짝수일 때만 전송 가능한 크기를 계산한다.
def planar_payload_size(width, height):
    return width * height * 3 // 2 + PLANAR_HEADER.size if width % 2 == height % 2 == 0 else 0
