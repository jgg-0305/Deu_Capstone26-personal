# 분리된 PostgreSQL 테스트 스키마와 임시 디렉터리에서 권한, 파일 삭제, 공유 원본과 재시도를 확인한다. 사건 저장과 알림 대기열 및
# 이미지 관련 API도 함께 검사한다.
"""독립 PostgreSQL 스키마와 임시 파일로 삭제 권한·공유 영상·실패 복구를 검증한다."""

from contextlib import contextmanager
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import psycopg
import numpy as np
from cryptography.fernet import Fernet
from httpx import URL
from psycopg import sql
from psycopg.rows import dict_row
from fastapi.testclient import TestClient

from backend.api import app, database, resume_rtsp
from backend.analysis_media import read_snapshot
from backend.latest_status import LatestStatusCache, snapshot_version
from redis.exceptions import ConnectionError as RedisConnectionError
from backend.behavior_upload import bundled_behavior_artifact
from backend.kakao_notify import deliver_next, message
from backend.kakao_images import signed_url
from backend.rtsp_registration import resolve_source
from backend.worker import encode_event_image
from backend.storage import managed_path, prepare_purge


@unittest.skipUnless(os.environ.get('CCTV_TEST_DATABASE_URL'), '별도 테스트 DB 연결이 필요합니다.')
class StorageCleanupTests(unittest.TestCase):
    def setUp(self):
        self.dsn = os.environ['CCTV_TEST_DATABASE_URL']
        self.schema = 'test_storage_' + uuid4().hex
        with psycopg.connect(self.dsn) as db:
            db.execute(sql.SQL('CREATE SCHEMA {}').format(sql.Identifier(self.schema)))
        self.addCleanup(self.drop_schema)
        with self.db() as db:
            for migration in sorted(Path('backend/migrations').glob('*.sql')):
                db.execute(migration.read_text())
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        for name in ('backend.storage.UPLOAD_DIR', 'backend.samples.UPLOAD_DIR', 'backend.analysis_media.UPLOAD_DIR'):
            guard = patch(name, self.folder)
            guard.start()
            self.addCleanup(guard.stop)
        token = patch.dict(os.environ, CCTV_WORKER_TOKEN='worker-token-for-storage-tests-only')
        token.start()
        self.addCleanup(token.stop)

        def connection():
            with self.db() as db:
                yield db
        app.dependency_overrides[database] = connection
        self.addCleanup(app.dependency_overrides.pop, database)
        self.client = TestClient(app, raise_server_exceptions=False)
        self.addCleanup(self.client.close)
        self.client.headers['X-CCTV-Request'] = '1'
        self.owner, self.token = self.user('owner')
        self.client.cookies.set('cctv_session', self.token)

    @contextmanager
    def db(self):
        with psycopg.connect(self.dsn, row_factory=dict_row) as db:
            db.execute(sql.SQL('SET search_path TO {}, public').format(sql.Identifier(self.schema)))
            yield db

    def drop_schema(self):
        with psycopg.connect(self.dsn) as db:
            db.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(self.schema)))

    def user(self, role):
        token = uuid4().hex
        with self.db() as db:
            user = db.execute('INSERT INTO users(display_name, role) VALUES (%s, %s) RETURNING id', ('삭제 검증 계정', role)).fetchone()['id']
            db.execute("INSERT INTO auth_sessions(user_id, token_hash, expires_at) VALUES (%s, %s, now() + interval '1 hour')",
                       (user, hashlib.sha256(token.encode()).hexdigest()))
        return user, token

    def test_preview_reuses_only_current_file_and_run(self):
        # 동일한 파일의 반복 조회, 실행 교체, 파일 교체, 삭제를 차례로 재현한다.
        # 파일을 다시 읽는 횟수와 함께 이미지 요청이 Redis 요약을 거치지 않는지도 검사한다.
        source = self.source()
        camera, run = source["camera"], source["run"]
        path = self.folder / f"{camera}.analysis.json"
        cache = LatestStatusCache(Mock())
        path.write_text(json.dumps({"run_id": run, "image": "A"}))
        with patch("backend.latest_status.read_snapshot", wraps=read_snapshot) as read:
            for _ in range(3):
                self.assertEqual(cache.preview(camera, run)["image"], "A")
            self.assertEqual(read.call_count, 1)
            self.assertIsNone(cache.preview(camera, str(uuid4())))
            new = path.with_suffix(".part")
            new.write_text(json.dumps({"run_id": run, "image": "B"}))
            new.replace(path)
            self.assertEqual(cache.preview(camera, run)["image"], "B")
            path.unlink()
            self.assertIsNone(cache.preview(camera, run))
        cache.client.mget.assert_not_called()

    def test_batch_snapshot_preserves_json_for_preview_cached_summary_and_missing_file(self):
        preview, cached, missing = self.source(), self.source(), self.source()
        full = {"run_id": preview["run"], "image": "preview", "phase": "분석 중",
                "people": [{"points": [[.2, .3, .9]], "observed": True, "label": None}]}
        (self.folder / f"{preview['camera']}.analysis.json").write_text(json.dumps(full))
        (self.folder / f"{missing['camera']}.analysis.json").unlink()
        summary = {"run_id": cached["run"], "fps": 2.95, "people": []}
        redis = Mock()
        redis.mget.return_value = [json.dumps([snapshot_version(cached["camera"]), summary])]
        params = [("camera_id", source["camera"]) for source in (preview, cached, missing)]
        with patch.object(app.state, "latest_status_cache", LatestStatusCache(redis), create=True):
            result = self.client.get("/api/v1/cameras/snapshots", params=params + [("image_id", preview["camera"])])
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json(), {preview["camera"]: full, cached["camera"]: summary, missing["camera"]: None})
        redis.mget.assert_called_once()

    def test_batch_snapshot_checks_ownership_and_falls_back_when_redis_is_down(self):
        visible, hidden, foreign = self.source(), self.source(), self.source()
        visible_camera, hidden_camera, foreign_camera = [source["camera"] for source in (visible, hidden, foreign)]
        foreign_owner, _ = self.user("owner")
        with self.db() as db:
            db.execute("UPDATE cameras SET owner_id = %s WHERE id = %s", (foreign_owner, foreign_camera))
        for source in (visible, hidden):
            (self.folder / f"{source['camera']}.analysis.json").write_text(json.dumps({
                "run_id": source["run"], "fps": 5.0, "image": "preview",
                "people": [{"label": 6, "score": .91, "points": [[.2, .3, .9]]}],
            }))
        redis = Mock()
        # 캐시가 끊겨도 권한 필터, 선택 채널 이미지, 나머지 채널 요약이 유지되는지 확인한다.
        redis.mget.side_effect = RedisConnectionError()
        with patch.object(app.state, "latest_status_cache", LatestStatusCache(redis), create=True):
            result = self.client.get("/api/v1/cameras/snapshots", params=[
                ("camera_id", str(visible_camera)), ("camera_id", str(hidden_camera)),
                ("camera_id", str(foreign_camera)), ("image_id", str(visible_camera)),
                ("image_id", str(foreign_camera)),
            ])
        self.assertEqual(result.status_code, 200, result.text)
        rows = result.json()
        self.assertEqual(set(rows), {str(visible_camera), str(hidden_camera)})
        self.assertEqual(rows[str(visible_camera)]["image"], "preview")
        self.assertEqual(rows[str(hidden_camera)]["people"], [{"label": 6, "score": .91}])
        self.assertNotIn("image", rows[str(hidden_camera)])
        redis.mget.assert_called_once()

    def source(self, filename=None, sample=False):
        filename = filename or f'{uuid4()}.mp4'
        if not sample:
            (self.folder / filename).write_bytes(b'original-video' * 20)
        with self.db() as db:
            camera = db.execute('''INSERT INTO cameras(owner_id, name, source_type, source_storage_key)
                                   VALUES (%s, %s, %s, %s) RETURNING id''',
                                (self.owner, '삭제 검증 ' + uuid4().hex, 'sample' if sample else 'file',
                                 'demo-1.mp4' if sample else 'uploads/' + filename)).fetchone()['id']
            run = db.execute('''INSERT INTO inference_runs(camera_id, worker_id, status, lease_expires_at, config_snapshot)
                                VALUES (%s, 'test', 'running', now() + interval '1 hour',
                                        '{"rule_version":"stand-pos-v1"}') RETURNING id, lease_token''', (camera,)).fetchone()
            media = db.execute('''INSERT INTO media_assets(run_id, kind, storage_key, mime_type, size_bytes, sha256, status, ready_at)
                                  VALUES (%s, 'source', %s, 'video/mp4', 280, %s, 'ready', now()) RETURNING id''',
                               (run['id'], f"samples/{run['id']}/demo-1.mp4" if sample else f"uploads/{run['id']}/{filename}", 'a' * 64)).fetchone()['id']
        (self.folder / f'{camera}.analysis.json').write_bytes(b'{}')
        (self.folder / f"{run['id']}.timeline.jsonl").write_bytes(b'{}\n')
        return {'camera': str(camera), 'run': str(run['id']), 'lease': str(run['lease_token']), 'media': str(media), 'filename': filename}

    def event(self, source, photo=None):
        body = {'lease_token': source['lease'], 'producer_event_key': uuid4().hex,
                'event_type': 'theft_suspected', 'detection_method': 'rule', 'rule_code': 'stand_pos',
                'rule_version': 'stand-pos-v1', 'detected_at': datetime.now(timezone.utc).isoformat(),
                'evidence': {'reason': 'pos_timeout'}}
        if photo is not None:
            body["image_jpeg"] = photo
        response = self.client.post('/internal/v1/runs/' + source['run'] + '/events', json=body,
                                    headers={'Authorization': 'Bearer worker-token-for-storage-tests-only'})
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()['id'], body

    def test_live_clip_is_linked_playable_and_removed_with_its_event(self):
        source = self.source()
        with self.db() as db:
            db.execute("""
                UPDATE cameras SET source_type = 'rtsp', source_storage_key = NULL,
                    source_uri = 'rtsp://127.0.0.1:8554/sample' WHERE id = %s
            """, (source["camera"],))
        event_id, _ = self.event(source)
        path = f"/internal/v1/runs/{source['run']}/events/{event_id}/clip?duration_ms=3000"
        headers = {"Authorization": "Bearer worker-token-for-storage-tests-only",
                   "X-CCTV-Lease": source["lease"], "Content-Type": "video/mp4"}
        video = b"\x00\x00\x00\x18ftypmp42" + b"video" * 20
        for _ in range(2):
            response = self.client.post(path, content=video, headers=headers)
            self.assertEqual(response.status_code, 204, response.text)
        event = self.client.get("/api/v1/events").json()[0]
        self.assertEqual(event["media_kind"], "clip")
        media_url = f"/api/v1/media/{event['media_id']}"
        response = self.client.get(media_url, headers={"Range": "bytes=0-11"})
        self.assertEqual(response.status_code, 206, response.text)
        self.assertEqual(response.content, video[:12])
        _, other = self.user("owner")
        self.client.cookies.set("cctv_session", other)
        self.assertEqual(self.client.get(media_url).status_code, 404)
        self.client.cookies.set("cctv_session", self.token)
        self.assertEqual(self.client.delete(f"/api/v1/events/{event_id}").status_code, 204)
        self.assertEqual(self.client.get(media_url).status_code, 404)
        self.assertFalse((self.folder / f"{event_id}.mp4").exists())
        self.assertEqual(self.client.post(path, content=video, headers=headers).status_code, 404)

    def test_direct_rtsp_registration_encrypts_credentials_and_respects_network_limits(self):
        models = {}
        with self.db() as db:
            db.execute("UPDATE users SET username='operator', password_hash='test' WHERE id=%s",
                       (self.owner,))
            for role, name, digest in (("pose", "human_pose", "a" * 64), ("object", "store_objects", "b" * 64),
                                       ("behavior", "behavior", bundled_behavior_artifact()["sha256"])):
                model = db.execute("""
                    INSERT INTO model_artifacts(role,name,version,sha256,storage_key,size_bytes,labels,preprocessing)
                    VALUES (%s,%s,'test',%s,%s,1,'{}','{}')
                    RETURNING id
                """, (role, name, digest, name)).fetchone()
                models[role] = str(model["id"])
        values = {"CCTV_RTSP_USERS": "operator", "CCTV_RTSP_NETWORKS": "172.30.1.0/24",
                  "CCTV_RTSP_CREDENTIAL_KEY": Fernet.generate_key().decode(),
                  "CCTV_RTSP_PORTS": "554", "CCTV_DEFAULT_POSE_MODEL": "human_pose",
                  "CCTV_DEFAULT_BEHAVIOR_MODEL": "behavior", "CCTV_RETIRED_MODELS": ""}
        payload = {"name": "테스트 IP 카메라", "ip": "172.30.1.61",
                   "camera_username": "camera@local", "camera_password": "only#camera"}
        discovery_input = {key: value for key, value in payload.items() if key != "name"}
        onvif_profile = {"service": "media", "token": "first", "name": "주 스트림", "width": "1920", "height": "1080"}
        url = "/api/v1/cameras/rtsp/direct"
        with patch.dict(os.environ, values):
            for blocked in ({"ip": "127.0.0.1"}, {"ip": "172.30.2.61"}, {"port": 5432}):
                self.assertEqual(self.client.post(url, json=payload | blocked).status_code, 403)
            self.assertEqual(self.client.post(url, json=payload).status_code, 403)
            self.client.base_url = URL("https://testserver")
            with patch("backend.onvif.discover", return_value=[onvif_profile]) as find:
                discovery = "/api/v1/cameras/onvif/discover"
                self.assertEqual(self.client.post(discovery, json=discovery_input | {"ip": "127.0.0.1"}).status_code, 403)
                find.assert_not_called()
                response = self.client.post(discovery, json=discovery_input)
                self.assertEqual(response.json(), {"profiles": [onvif_profile]})
            onvif = "/api/v1/cameras/onvif"
            selected = payload | {"service": "media", "token": "first"}
            with patch("backend.onvif.discover", return_value="rtsp://172.30.1.62:554/stream1"), \
                    patch("backend.onvif.video_available") as probe:
                self.assertEqual(self.client.post(onvif, json=selected).status_code, 422)
                probe.assert_not_called()
            with patch("backend.onvif.discover", return_value="rtsp://172.30.1.61:554/live"), \
                    patch("backend.onvif.video_available") as probe:
                probe.return_value = False
                self.assertEqual(self.client.post(onvif, json=selected).status_code, 422)
                with self.db() as db:
                    self.assertEqual(db.execute("SELECT count(*) AS count FROM cameras").fetchone()["count"], 0)
                probe.return_value = True
                created = self.client.post(onvif, json=selected | {"name": "ONVIF 테스트"})
                self.assertEqual(created.status_code, 201, created.text)
                self.assertNotIn(payload["camera_password"], created.text)
                self.assertEqual(self.client.delete("/api/v1/cameras/" + created.json()["id"]).status_code, 204)
            response = self.client.post(url, json=payload)
            self.assertEqual(response.status_code, 201, response.text)
            camera_id = response.json()["id"]
            self.assertEqual(response.json()["status"], "queued")
            self.assertNotIn(payload["camera_password"], response.text)
            with self.db() as db:
                row = db.execute("""
                    SELECT c.source_uri, b.camera_id AS rtsp_camera_id, b.auth_token AS rtsp_auth_token
                    FROM cameras c JOIN rtsp_camera_registrations b ON b.camera_id=c.id WHERE c.id=%s
                """, (camera_id,)).fetchone()
            self.assertEqual(row["source_uri"], "rtsp://172.30.1.61:554/stream1")
            self.assertNotIn(payload["camera_password"], row["rtsp_auth_token"])
            self.assertEqual(resolve_source("operator", row),
                             "rtsp://camera%40local:only%23camera@172.30.1.61:554/stream1")
            headers = {"Authorization": "Bearer worker-token-for-storage-tests-only"}
            job = self.client.post("/internal/v1/jobs/claim?kind=live", headers=headers).json()
            run = self.client.post("/internal/v1/runs", headers=headers, json={
                "camera_id": camera_id, "job_id": job["id"], "claim_token": job["claim_token"],
                "worker_id": "test-worker", "models": models, "rule_version": "stand-pos-v1",
            })
            self.assertEqual(run.status_code, 201, run.text)
            self.assertTrue(run.json()["shared_rtsp"])
            self.assertNotIn("rtsp_url", run.json())
            run_id = run.json()["id"]
            frames_path = f"/internal/v1/runs/{run_id}/frames"
            self.assertEqual(self.client.get(frames_path, headers={"X-CCTV-Lease": run.json()["lease_token"]}).status_code, 401)
            lease_headers = headers | {"X-CCTV-Lease": run.json()["lease_token"]}
            with patch("backend.api.analysis_frames", return_value=iter((b"shared-frame",))) as reader:
                result = self.client.get(frames_path, headers=lease_headers)
                self.assertEqual(result.content, b"shared-frame")
                reader.assert_called_once_with("rtsp://camera%40local:only%23camera@172.30.1.61:554/stream1")
            with patch("backend.api.analysis_frames", return_value=iter((b"shared-frame",))) as reader:
                self.client.get(frames_path, headers=lease_headers | {"X-CCTV-Frame-Format": "yuv420p"})
                reader.assert_called_once_with(
                    "rtsp://camera%40local:only%23camera@172.30.1.61:554/stream1", planar=True)
            clip_path = f"/internal/v1/runs/{run_id}/recording?event_ms=20000"
            with patch("backend.api.sources.recording", return_value=(b"clip", 1000)) as recording:
                self.assertEqual(self.client.get(clip_path, headers=lease_headers).content, b"clip")
                recording.assert_called_once_with(
                    "rtsp://camera%40local:only%23camera@172.30.1.61:554/stream1", 20000, 25000)
            self.assertNotIn(payload["camera_password"], self.client.get("/api/v1/cameras").text)
            self.assertEqual(self.client.delete(f"/api/v1/cameras/{camera_id}").status_code, 204)
            with self.db() as db:
                self.assertIsNone(db.execute("SELECT 1 FROM rtsp_camera_registrations WHERE camera_id=%s",
                                             (camera_id,)).fetchone())

    def test_rename_updates_past_events_and_bulk_delete_is_atomic(self):
        source = self.source()
        one, _ = self.event(source)
        two, _ = self.event(source)
        response = self.client.patch(f"/api/v1/cameras/{source['camera']}", json={"name": "새 입구"})
        self.assertEqual(response.status_code, 200, response.text)
        rows = self.client.get("/api/v1/events").json()
        self.assertEqual({row["camera_name"] for row in rows}, {"새 입구"})
        bad = self.client.post("/api/v1/events/delete", json={"event_ids": [one, str(uuid4())]})
        self.assertEqual(bad.status_code, 404, bad.text)
        self.assertEqual(len(self.client.get("/api/v1/events").json()), 2)
        good = self.client.post("/api/v1/events/delete", json={"event_ids": [one, two]})
        self.assertEqual(good.status_code, 204, good.text)
        self.assertEqual(self.client.get("/api/v1/events").json(), [])
        self.assertTrue((self.folder / source["filename"]).is_file())

    def test_restart_requeues_a_stopped_rtsp_camera_once_with_its_settings(self):
        source = self.source()
        with self.db() as db:
            db.execute("""
                UPDATE cameras SET source_type='rtsp', source_storage_key=NULL,
                    source_uri='rtsp://127.0.0.1:8554/sample' WHERE id=%s
            """, (source["camera"],))
            db.execute("UPDATE inference_runs SET status='stopped',ended_at=now() WHERE id=%s", (source["run"],))
            db.execute("""
                INSERT INTO analysis_jobs(camera_id,status,threshold,settings)
                VALUES (%s,'stopped',0.9,'{"detection_interval":2,"pose_model":"human_pose"}')
            """, (source["camera"],))
            for role, name, digest in (("pose","human_pose","a" * 64),
                                       ("behavior","behavior",bundled_behavior_artifact()["sha256"])):
                db.execute("""
                    INSERT INTO model_artifacts(role,name,version,sha256,storage_key,size_bytes,labels,preprocessing)
                    VALUES (%s,%s,'test',%s,%s,1,'{}','{}')
                """, (role, name, digest, name))
        with patch("backend.api.resolve_source"), patch.dict(os.environ, {"CCTV_RETIRED_MODELS": "",
                                                                           "CCTV_DEFAULT_BEHAVIOR_MODEL": "behavior"}):
            for _ in range(2):
                with self.db() as db:
                    resume_rtsp(db)
        with self.db() as db:
            rows = db.execute("SELECT settings, threshold FROM analysis_jobs WHERE camera_id=%s AND status='queued'",
                              (source["camera"],)).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["settings"]["detection_interval"], 2)
        self.assertEqual(rows[0]["threshold"], .9)

    def test_kakao_live_event_is_queued_once_and_sent_without_network(self):
        source = self.source()
        with self.db() as db:
            db.execute("""
                INSERT INTO oauth_accounts (user_id, provider, provider_subject, token_secret_ref)
                VALUES (%s, 'kakao', '123', %s)
            """, (self.owner, 'local-kakao:' + str(self.owner)))
        file_event, _ = self.event(source)
        with self.db() as db:
            self.assertIsNone(db.execute("SELECT status FROM notification_deliveries WHERE event_id = %s",
                                         (file_event,)).fetchone())
            db.execute("""
                UPDATE cameras SET source_type = 'rtsp', source_storage_key = NULL,
                    source_uri = 'rtsp://127.0.0.1:8554/sample' WHERE id = %s
            """, (source['camera'],))
        event, body = self.event(source)
        replay = self.client.post('/internal/v1/runs/' + source['run'] + '/events', json=body,
                                  headers={'Authorization': 'Bearer worker-token-for-storage-tests-only'})
        self.assertEqual(replay.json()['id'], event)
        with self.db() as db, patch('backend.kakao_notify.send') as send:
            self.assertTrue(deliver_next(db, Mock(), 'https://example.test'))
            self.assertFalse(deliver_next(db, Mock(), 'https://example.test'))
            send.assert_called_once()
            delivery = db.execute("SELECT status, attempt_count FROM notification_deliveries WHERE event_id = %s",
                                  (event,)).fetchone()
            self.assertEqual(delivery, {'status': 'sent', 'attempt_count': 1})
        events = self.client.get('/api/v1/events').json()
        self.assertEqual(next(row['kakao_status'] for row in events if row['id'] == event), 'sent')

    def test_kakao_image_requires_signature_and_disappears_on_event_deletion(self):
        self.check_kakao_image_for_source(rtsp=False)

    def test_rtsp_kakao_image_is_included_without_file_alerts(self):
        self.check_kakao_image_for_source(rtsp=True)

    def check_kakao_image_for_source(self, *, rtsp):
        source = self.source()
        with self.db() as db:
            if rtsp:
                db.execute("""UPDATE cameras SET source_type='rtsp', source_storage_key=NULL,
                           source_uri='rtsp://192.0.2.10:554/stream1' WHERE id=%s""", (source['camera'],))
            db.execute("""
                INSERT INTO oauth_accounts (user_id, provider, provider_subject, token_secret_ref)
                VALUES (%s, 'kakao', '123', %s)
            """, (self.owner, 'local-kakao:' + str(self.owner)))
        photo = encode_event_image(np.zeros((1080, 1920, 3), dtype=np.uint8))
        with patch.dict(os.environ, {
            'CCTV_KAKAO_INCLUDE_FILES': '0' if rtsp else '1',
            'CCTV_KAKAO_IMAGE_BASE_URL': 'https://test.example.com',
            'CCTV_KAKAO_IMAGE_SECRET': 'test-image-secret-not-for-production',
        }):
            event_id, _ = self.event(source, photo)
            with self.db() as db, patch('backend.kakao_notify.send') as send:
                self.assertTrue(deliver_next(db, Mock(), 'https://example.test'))
                delivery = send.call_args.args[1]
                link = signed_url(delivery['event_id'], delivery['image_expires_at'])
                self.assertEqual(message(delivery, 'https://example.test')['content']['image_url'], link)
            url = urlsplit(link)
            endpoint = url.path + '?' + url.query
            unauthenticated = TestClient(app, raise_server_exceptions=False)
            self.addCleanup(unauthenticated.close)
            image = unauthenticated.get(endpoint)
            self.assertEqual(image.headers['content-type'], 'image/jpeg')
            self.assertEqual(image.content, base64.b64decode(photo))
            params = parse_qs(url.query)
            params['sig'] = '0' * 64
            invalid = unauthenticated.get(url.path, params=params)
            self.assertEqual(invalid.status_code, 404)
            self.assertEqual(self.client.delete('/api/v1/events/' + event_id).status_code, 204)
            self.assertEqual(unauthenticated.get(endpoint).status_code, 404)
            with self.db() as db:
                self.assertIsNone(db.execute("SELECT event_id FROM kakao_event_images WHERE event_id = %s",
                                             (event_id,)).fetchone())

    def test_kakao_callback_checks_state_and_connects_only_once(self):
        origin = 'http://127.0.0.1:8000'
        with TestClient(app, base_url=origin) as browser, patch.dict(os.environ, {
            'CCTV_KAKAO_REST_API_KEY': 'mock-app-key', 'CCTV_KAKAO_REDIRECT_URI': origin + '/kakao/callback',
            'CCTV_KAKAO_PROFILE_SCOPE': 'profile_nickname',
        }), patch('backend.kakao_notify.SECRET_DIR', self.folder), patch('backend.kakao_notify.request') as kakao:
            browser.cookies.set('cctv_session', self.token)
            self.assertFalse(browser.get('/api/v1/kakao/status').json()['connected'])
            pending = browser.post('/api/v1/kakao/login', headers={'X-CCTV-Request': '1'})
            self.assertEqual(pending.status_code, 200, pending.text)
            redirect = urlsplit(pending.json()['url'])
            self.assertEqual((redirect.scheme, redirect.hostname), ('https', 'kauth.kakao.com'))
            params = parse_qs(redirect.query)
            self.assertEqual(params['scope'], ['talk_message,profile_nickname'])
            state = params['state'][0]

            bad = browser.get('/kakao/callback', params={'state': 'wrong', 'code': 'code'}, follow_redirects=False)
            self.assertEqual(bad.headers['location'], '/?kakao=expired')
            kakao.assert_not_called()

            kakao.side_effect = [{'access_token': 'mock-access', 'refresh_token': 'mock-refresh'},
                                 {'id': 123}, {'scopes': [{'id': 'talk_message', 'agreed': True}]},
                                 {'id': 123, 'kakao_account': {'profile': {'nickname': '관제 계정'}}}]
            good = browser.get('/kakao/callback', params={'state': state, 'code': 'code'}, follow_redirects=False)
            self.assertEqual(good.headers['location'], '/?kakao=connected', good.text)
            status = browser.get('/api/v1/kakao/status').json()
            self.assertTrue(status['connected'])
            self.assertEqual(status['nickname'], '관제 계정')
            replay = browser.get('/kakao/callback', params={'state': state, 'code': 'code'}, follow_redirects=False)
            self.assertEqual(replay.headers['location'], '/?kakao=expired')
            self.assertEqual(kakao.call_count, 4)
            self.assertEqual(browser.post('/api/v1/kakao/logout', headers={'X-CCTV-Request': '1'}).status_code, 204)
            status = browser.get('/api/v1/kakao/status').json()
            self.assertFalse(status['connected'])
            self.assertIsNone(status['nickname'])
            self.assertEqual(browser.get('/api/v1/auth/me').status_code, 200)

    def test_event_delete_keeps_video_and_retry_cannot_restore_event(self):
        source = self.source()
        first, body = self.event(source)
        second, _ = self.event(source)
        self.assertEqual(self.client.post('/api/v1/events/' + first + '/reviews', json={'decision': 'false_positive'}).status_code, 201)
        for _ in range(2):
            self.assertEqual(self.client.delete('/api/v1/events/' + first).status_code, 204)
        self.assertEqual([e['id'] for e in self.client.get('/api/v1/events').json()], [second])
        self.assertEqual(self.client.get('/api/v1/cameras').json()[0]['event_count'], 1)
        self.assertEqual(self.client.get('/api/v1/media/' + source['media']).status_code, 200)
        self.assertTrue((self.folder / source['filename']).is_file())
        self.assertEqual(self.client.post('/api/v1/events/' + first + '/reviews', json={'decision': 'confirmed'}).status_code, 404)
        response = self.client.post('/internal/v1/runs/' + source['run'] + '/events', json=body,
                                    headers={'Authorization': 'Bearer worker-token-for-storage-tests-only'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(self.client.get('/api/v1/events').json()), 1)

    def test_article_event_requires_its_own_configured_rule_version(self):
        source = self.source()
        url = '/internal/v1/runs/' + source['run'] + '/events'
        headers = {'Authorization': 'Bearer worker-token-for-storage-tests-only'}
        body = {'lease_token': source['lease'], 'producer_event_key': uuid4().hex,
                'event_type': 'theft_suspected', 'detection_method': 'rule',
                'rule_code': 'article_trajectory', 'rule_version': 'article-trajectory-v4',
                'detected_at': datetime.now(timezone.utc).isoformat(),
                'evidence': {'reason': 'article_disappeared_near_hip'}}
        self.assertEqual(self.client.post(url, json=body, headers=headers).status_code, 422)
        with self.db() as db:
            db.execute("""UPDATE inference_runs SET config_snapshot =
                       config_snapshot || '{"article_rule_version":"article-trajectory-v4"}'::jsonb
                       WHERE id = %s""", (source['run'],))
        self.assertEqual(self.client.post(url, json=body, headers=headers).status_code, 201)
        self.event(source)

    def test_purge_frees_real_files_and_stops_queued_and_running_analysis(self):
        source = self.source()
        self.event(source)
        with self.db() as db:
            db.execute('INSERT INTO analysis_jobs(camera_id, threshold) VALUES (%s, .6)', (source['camera'],))
        before = sum(p.stat().st_size for p in self.folder.iterdir())
        result = self.client.delete('/api/v1/storage/' + source['camera'])
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()['freed_bytes'], before)
        self.assertEqual(list(self.folder.iterdir()), [])
        self.assertEqual(self.client.get('/api/v1/events').json(), [])
        self.assertEqual(self.client.get('/api/v1/storage').json()['total_bytes'], 0)
        self.assertEqual(self.client.get('/api/v1/media/' + source['media']).status_code, 404)
        self.assertEqual(self.client.post('/api/v1/cameras/' + source['camera'] + '/analysis', json={}).status_code, 404)
        blocked = self.client.post('/internal/v1/runs/' + source['run'] + '/snapshot',
                                   json={'lease_token': source['lease'], 'snapshot': {}},
                                   headers={'Authorization': 'Bearer worker-token-for-storage-tests-only'})
        self.assertEqual(blocked.status_code, 409)
        with self.db() as db:
            self.assertEqual(db.execute('SELECT status FROM analysis_jobs').fetchone()['status'], 'stopped')
        self.assertEqual(self.client.delete('/api/v1/storage/' + source['camera']).json()['freed_bytes'], 0)

    def test_permissions_and_csrf_protect_events_and_files(self):
        source = self.source()
        event, _ = self.event(source)
        routes = ['/api/v1/storage/' + source['camera'], '/api/v1/events/' + event]
        _, stranger = self.user('owner')
        self.client.cookies.set('cctv_session', stranger)
        for route in routes:
            self.assertEqual(self.client.delete(route).status_code, 404)
        self.assertEqual(self.client.get('/api/v1/storage').json()['sources'], [])
        _, viewer = self.user('demo_viewer')
        self.client.cookies.set('cctv_session', viewer)
        for route in routes:
            self.assertEqual(self.client.delete(route).status_code, 403)
        self.client.cookies.set('cctv_session', self.token)
        del self.client.headers['X-CCTV-Request']
        self.assertEqual(self.client.delete(routes[0]).status_code, 403)
        self.client.headers['X-CCTV-Request'] = '1'
        self.client.cookies.clear()
        self.assertEqual(self.client.delete(routes[0]).status_code, 401)
        self.assertTrue((self.folder / source['filename']).exists())

    def test_shared_original_is_counted_once_and_kept_until_last_source(self):
        first = self.source()
        second = self.source(filename=first['filename'])
        actual_bytes = sum(p.stat().st_size for p in self.folder.iterdir())
        self.assertEqual(self.client.get('/api/v1/storage').json()['total_bytes'], actual_bytes)
        result = self.client.delete('/api/v1/storage/' + first['camera']).json()
        self.assertTrue(result['shared_video_kept'])
        self.assertTrue((self.folder / second['filename']).exists())
        self.assertEqual(self.client.get('/api/v1/media/' + second['media']).status_code, 200)
        self.client.delete('/api/v1/storage/' + second['camera'])
        self.assertFalse((self.folder / second['filename']).exists())

    def test_file_in_use_is_retried_without_restoring_access(self):
        source = self.source()
        real_unlink = Path.unlink
        def fail_video(path, *args, **kwargs):
            if path.name == source['filename']:
                raise PermissionError('사용 중')
            return real_unlink(path, *args, **kwargs)
        with patch.object(Path, 'unlink', fail_video):
            result = self.client.delete('/api/v1/storage/' + source['camera'])
        self.assertEqual(result.json()['pending_files'], 1)
        self.assertEqual(self.client.get('/api/v1/media/' + source['media']).status_code, 404)
        self.assertTrue(self.client.get('/api/v1/storage').json()['sources'][0]['cleanup_pending'])
        self.assertEqual(self.client.delete('/api/v1/storage/' + source['camera']).json()['pending_files'], 0)
        self.assertFalse((self.folder / source['filename']).exists())

    def test_sample_and_unrelated_original_are_not_deleted(self):
        sample = self.folder / 'demo-1.mp4'
        sample.write_bytes(b'protected-sample')
        unrelated = self.folder / 'dataset-original.mp4'
        unrelated.write_bytes(b'protected-dataset')
        source = self.source(sample=True)
        result = self.client.delete('/api/v1/storage/' + source['camera'])
        self.assertEqual(result.status_code, 200, result.text)
        self.assertTrue(result.json()['sample_kept'])
        self.assertEqual(sample.read_bytes(), b'protected-sample')
        self.assertEqual(unrelated.read_bytes(), b'protected-dataset')

    def test_transaction_failure_cannot_delete_file(self):
        source = self.source()
        def fail_after_prepare(db, camera):
            prepare_purge(db, camera)
            raise RuntimeError('커밋 전 실패')
        with patch('backend.api.prepare_purge', fail_after_prepare):
            self.assertEqual(self.client.delete('/api/v1/storage/' + source['camera']).status_code, 500)
        self.assertTrue((self.folder / source['filename']).exists())
        with self.db() as db:
            self.assertIsNone(db.execute('SELECT purge_requested_at FROM cameras').fetchone()['purge_requested_at'])
            self.assertEqual(db.execute('SELECT count(*) AS n FROM storage_deletions').fetchone()['n'], 0)
            self.assertEqual(db.execute('SELECT status FROM inference_runs').fetchone()['status'], 'running')


class StoragePathTests(unittest.TestCase):
    def test_only_owned_storage_file_formats_are_accepted(self):
        for name in ('../demo-1.mp4', 'demo-1.mp4', '/tmp/video.mp4', f'{uuid4()}.pth'):
            with self.assertRaises(ValueError):
                managed_path(name)
        with tempfile.TemporaryDirectory() as directory, patch('backend.storage.UPLOAD_DIR', Path(directory)):
            target = Path(directory) / 'original'
            target.write_bytes(b'original')
            link = Path(directory) / f'{uuid4()}.mp4'
            try:
                link.symlink_to(target)
            except OSError:
                return  # Windows에서 심볼릭 링크 생성 권한이 없는 경우 경로 검사만 완료한다.
            with self.assertRaises(ValueError):
                managed_path(link.name)
            self.assertEqual(target.read_bytes(), b'original')
