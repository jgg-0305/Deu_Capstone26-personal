"""카메라 공유 수신기와 워커 사이의 내부 BGR 프레임 형식."""

from struct import Struct

HEADER = Struct("!IIdHH")  # 바이트 수, 연결 세대, 소스 시각(ms), 너비, 높이
MAX_PIXELS = 4096 * 2304
