# 웹 API와 관리 명령에 공통 PostgreSQL 연결을 제공한다. 환경 변수의 접속 문자열을 파싱해 예시 값과 형식 오류를 판별하고, 행을
# 열 이름으로 읽을 수 있게 사전 형태로 반환한다.
"""웹 API와 관리 명령에서 사용하는 PostgreSQL 연결."""

import os
from contextlib import contextmanager

import psycopg
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

_api_pool = None


class DatabaseConfigurationError(ValueError):
    """연결 문자열이 없거나 예시 값인 경우를 나타낸다."""


def database_url():
    dsn = os.environ.get("CCTV_DATABASE_URL", "").strip()
    if not dsn:
        raise DatabaseConfigurationError("CCTV_DATABASE_URL에 실제 PostgreSQL 연결 정보를 설정하세요.")
    try:
        options = conninfo_to_dict(dsn)
    except psycopg.ProgrammingError:
        raise DatabaseConfigurationError("CCTV_DATABASE_URL의 연결 문자열 형식을 확인하세요.") from None
    if options.get("user") == "USER" or options.get("password") == "PASSWORD":
        raise DatabaseConfigurationError("CCTV_DATABASE_URL의 USER와 PASSWORD를 실제 PostgreSQL 계정 값으로 바꾸세요.")
    return dsn


# 관리 명령과 연결 풀이 없는 API 실행 경로에서는 독립적인 DB 연결을 연다.
def connect():
    return psycopg.connect(database_url(), row_factory=dict_row, connect_timeout=5)


@contextmanager
def api_connections():
    """API가 실행되는 동안 제한된 수의 연결을 재사용한다."""
    global _api_pool
    try:
        dsn = database_url()
    except DatabaseConfigurationError:
        # 설정이 빠져도 API는 기동하고 DB 요청에서 기존 안내를 반환한다.
        yield
        return
    # 관제 조회마다 새로 연결하는 비용을 줄이고, 동시 요청이 많아도 DB 연결 수는 제한한다.
    with ConnectionPool(dsn, kwargs={"row_factory": dict_row, "connect_timeout": 5},
                        min_size=2, max_size=12, timeout=3, open=False) as pool:
        _api_pool = pool
        try:
            yield
        finally:
            _api_pool = None


# 요청이 끝나면 커넥션 컨텍스트가 트랜잭션을 마무리하고 연결을 반환하거나 닫는다.
@contextmanager
def api_connection():
    if _api_pool is None:
        with connect() as connection:
            yield connection
    else:
        with _api_pool.connection() as connection:
            yield connection
