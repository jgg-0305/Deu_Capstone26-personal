/*
 * React 관제 화면의 로그인, 소스, 사건 및 메뉴를 연결한다. API 응답을 기준으로 로그인과 작업 상태를 갱신하고, 영상 등록·삭제 및
 * 모델 변경 결과를 각 화면에 반영한다.
 */
import React, { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";
import { DeleteDialog, Storage } from "./storage.jsx";
import { configuredSettings, settingsForSource } from "./analysis-settings.js";
import {
  AnalysisFrame, AnalysisSettings, AnalysisStats, DisplaySettings, FileAnalysis, ModelStatus,
  initialDisplay, initialSettings, startWebcamFeed, useSnapshots,
} from "./analysis.jsx";

const types = {
  fall: "넘어짐", vandalism: "파손", arson: "방화", smoking: "흡연",
  abandon: "유기", theft_suspected: "도난 의심", assault: "폭행",
};
const methods = { model: "행동 모델", rule: "규칙 판정", hybrid: "모델 및 규칙" };
const states = {
  idle: "대기", queued: "분석 대기", starting: "준비 중", running: "분석 중",
  stopping: "종료 중", completed: "완료", failed: "실패", stopped: "중단",
};
const active = new Set(["queued", "starting", "running", "stopping"]);
const reviews = { confirmed: "확인됨", false_positive: "오탐", needs_review: "추가 검토" };

function position(ms) {
  if (ms == null) return "영상 시점 미기록";
  const seconds = Math.floor(ms / 1000);
  return Math.floor(seconds / 60) + ":" + String(seconds % 60).padStart(2, "0");
}

async function request(path, body, method = body === undefined ? "GET" : "POST", signal) {
  // 영상과 가중치는 파일 자체가 요청 본문이다. 파일명과 설정은 호출부가 쿼리에 넣고,
  // 나머지 요청은 JSON으로 직렬화한다. 본문이 없는 조회에는 Content-Type을 붙이지 않는다.
  const file = body instanceof File;
  const response = await fetch("/api/v1" + path, {
    method,
    signal,
    headers: { "X-CCTV-Request": "1", ...(body !== undefined && { "Content-Type": file ? "application/octet-stream" : "application/json" }) },
    body: file ? body : body === undefined ? undefined : JSON.stringify(body),
  });
  // 중지·삭제처럼 본문이 없는 성공 응답을 JSON으로 읽으면 파싱 오류가 발생한다.
  if (response.status === 204) return null;
  const data = await response.json();
  if (!response.ok) {
    const message = {
      401: typeof data.detail === "string" ? data.detail : "다시 로그인하세요.", 403: typeof data.detail === "string" ? data.detail : "이 작업에는 운영자 권한이 필요합니다.",
      409: typeof data.detail === "string" ? data.detail : "이미 등록되었거나 요청된 항목입니다.",
    }[response.status];
    const error = new Error(message || (typeof data.detail === "string" ? data.detail : "요청 내용을 확인하세요."));
    error.status = response.status;
    throw error;
  }
  return data;
}

function Video({ mediaId, cameraId, time, onError }) {
  const url = cameraId ? "/api/v1/cameras/" + encodeURIComponent(cameraId) + "/video" :
    "/api/v1/media/" + encodeURIComponent(mediaId);
  return <video key={url} controls playsInline preload="metadata"
    src={url}
    onLoadedMetadata={(event) => {
      if (time != null) event.currentTarget.currentTime = Math.min(time / 1000, event.currentTarget.duration);
    }}
    onError={onError} />;
}

function Login({ onSubmit, busy }) {
  const [register, setRegister] = useState(false);
  const title = register ? "회원가입" : "로그인";
  return <section className="login panel">
    <span className="brand-mark" aria-hidden="true">◉</span>
    <h1>{title}</h1>
    <div className="switch" aria-label="접속 방식">
      <button type="button" aria-pressed={!register} disabled={busy} onClick={() => setRegister(false)}>로그인</button>
      <button type="button" aria-pressed={register} disabled={busy} onClick={() => setRegister(true)}>회원가입</button>
    </div>
    <form key={title} onSubmit={(event) => {
      event.preventDefault();
      const fields = Object.fromEntries(new FormData(event.currentTarget));
      onSubmit(register ? "register" : "login", fields);
    }}>
      {register && <>
        <label htmlFor="display-name">이름</label>
        <input id="display-name" name="display_name" required maxLength={120} autoComplete="name" />
      </>}
      <label htmlFor="username">아이디</label>
      <input id="username" name="username" required autoComplete="username" maxLength={32} />
      <label htmlFor="password">비밀번호{register && " (8자 이상)"}</label>
      <input id="password" name="password" type="password" required
        minLength={register ? 8 : 1} maxLength={128} autoComplete={register ? "new-password" : "current-password"} />
      <button className="primary" disabled={busy}>{register ? "계정 만들기" : "로그인하기"}</button>
    </form>
  </section>;
}

const liveTypes = new Set(["webcam", "rtsp"]);

function WebcamVideo({ stream }) {
  const video = useRef(null);
  useEffect(() => {
    const element = video.current;
    element.srcObject = stream;
    return () => { element.srcObject = null; };
  }, [stream]);
  return <video ref={video} autoPlay muted playsInline aria-label="웹캠 실시간 영상" />;
}

function RtspPreview({ source }) {
  const image = useRef(null);
  // 연결을 요청한 시점과 실제 첫 이미지가 표시되는 시점을 구분한다.
  // 첫 이미지가 도착하면 연결 제한 시간을 해제하고, 중지하면 이미지 요청을 끊는다.
  const [playing, setPlaying] = useState(false);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const element = image.current;
    return () => { element.removeAttribute("src"); };
  }, [playing]);
  useEffect(() => {
    if (!playing || ready) return;
    const timer = setTimeout(() => { setPlaying(false); setFailed(true); }, 18000);
    return () => clearTimeout(timer);
  }, [playing, ready]);
  return <>
    {playing && <img ref={image} className="live-feed" src={"/api/v1/cameras/" + encodeURIComponent(source.id) + "/live"}
      alt={source.name + " 실시간 영상"} hidden={!ready} onLoad={() => setReady(true)}
      onError={() => { setPlaying(false); setReady(false); setFailed(true); }} />}
    {(!playing || !ready) && <div className="tile-screen" role="status">{playing ? "카메라에 연결 중…" :
      failed ? "연결할 수 없습니다. 카메라 주소, 서버 권한과 네트워크를 확인하세요." : "미리보기가 중지되었습니다."}</div>}
    <div className="tile-footer live-actions"><span>IP 카메라 (RTSP) · 실시간 미리보기</span>
      <button type="button" onClick={() => {
        setReady(false); setFailed(false); setPlaying(!playing);
      }}>{playing ? "중지" : failed ? "다시 연결" : "연결"}</button>
    </div>
  </>;
}

function SourceTile({ source, selected, onSelect, onVideoError, rename, remove, style, hidden, snapshot, display, pending }) {
  const live = liveTypes.has(source.source_type);
  const [overlay, setOverlay] = useState(true);
  const [editing, setEditing] = useState(false);
  const [savingName, setSavingName] = useState(false);
  const [nameError, setNameError] = useState("");
  const renameDialog = useRef(null);
  useEffect(() => {
    const dialog = renameDialog.current;
    if (editing && dialog && !dialog.open) dialog.showModal();
  }, [editing]);
  // 재분석 직후에는 새 실행 정보와 직전 실행의 스냅샷이 잠시 공존할 수 있다.
  // 같은 실행의 이미지만 사용해 이전 사람 ID나 관절이 새 영상 위에 남지 않게 한다.
  const workerPreview = source.status === "running" && snapshot?.image && snapshot.run_id === source.run_id;
  const visibleDisplay = overlay ? display : {
    box: false, id: false, points: false, label: false,
  };
  async function saveName(event) {
    event.preventDefault();
    const name = new FormData(event.currentTarget).get("name").trim();
    setNameError("");
    if (!name) { setNameError("표시 이름을 입력하세요."); return; }
    setSavingName(true);
    try {
      await rename(name);
      renameDialog.current?.close();
    } catch (error) { setNameError(error.message); }
    finally { setSavingName(false); }
  }
  return <article className={"tile" + (selected ? " selected" : "")} style={style} hidden={hidden}>
    <div className="tile-head">
      <button className="tile-name" aria-current={selected} onClick={onSelect}>{source.name}</button>
      <span className={"tile-state " + source.status}>{states[source.status] ?? source.status}</span>
      <div className="tile-actions">
        <div className="switch overlay-toggle" aria-label="영상 표시 방식">
          <button type="button" aria-pressed={!overlay} onClick={() => setOverlay(false)}>원본</button>
          <button type="button" aria-pressed={overlay} onClick={() => setOverlay(true)}>AI 분석</button>
        </div>
        {rename && <button type="button" aria-label={source.name + " 이름 수정"} aria-haspopup="dialog"
          onClick={() => { setNameError(""); setEditing(true); }}>이름 수정</button>}
        {remove && <button className="tile-remove" type="button" aria-label={source.name + " 제거"}
          title="영상 소스 제거" disabled={pending} onClick={remove}>×</button>}
      </div>
    </div>
    {rename && <dialog ref={renameDialog} className="panel source-rename-dialog"
      aria-labelledby={"source-rename-title-" + source.id} onClose={() => setEditing(false)}
      onCancel={(event) => { if (savingName) event.preventDefault(); }}>
      <h2 id={"source-rename-title-" + source.id}>영상 소스 이름 수정</h2>
      {editing && <form onSubmit={saveName}>
        <label htmlFor={"source-rename-" + source.id}>새 표시 이름</label>
        <input id={"source-rename-" + source.id} name="name" defaultValue={source.name} maxLength={120} required autoFocus />
        {nameError && <p className="form-error" role="alert">{nameError}</p>}
        <div className="delete-actions">
          <button type="button" disabled={savingName} onClick={() => renameDialog.current?.close()}>취소</button>
          <button className="primary" type="submit" disabled={savingName}>저장</button>
        </div>
      </form>}
    </dialog>}
    {workerPreview && (live || overlay)
      ? <AnalysisFrame snapshot={snapshot} display={visibleDisplay} /> :
      source.source_type === "webcam" ? source.stream ? <WebcamVideo stream={source.stream} /> :
        <div className="tile-screen">브라우저에서 웹캠을 다시 연결하세요.</div> :
      source.source_type === "rtsp" ? !hidden && (overlay
        ? <div className="tile-screen" role="status">{
          snapshot?.phase === "reconnecting" ? "RTSP 영상에 다시 연결 중…" :
          source.status === "queued" ? (source.worker_connected ? "분석 대기 중…" : "분석 워커 연결 대기 중…") :
          source.status === "failed" ? "AI 분석을 시작하지 못했습니다. 연결 설정을 확인하고 다시 분석하세요." :
          source.status === "stopped" || source.status === "idle" ? "AI 분석이 중지됐습니다. 모델 설정에서 다시 분석할 수 있습니다." :
          "실시간 분석 영상을 준비 중…"
        }</div>
        : <RtspPreview source={source} />) :
      !hidden && <FileAnalysis source={source} display={visibleDisplay} enabled={overlay} onError={onVideoError} />}
    <ModelStatus source={source} snapshot={snapshot} />
    <div className="tile-footer live-actions">
      <span>{live ? (source.source_type === "rtsp" ? "IP 카메라 (RTSP)" : "웹캠") :
        source.original_filename || source.sample}
      {snapshot && " · " + snapshot.frame_count + "프레임 · " + snapshot.people.length + "명"} · 사건 {source.event_count}건</span>
      {source.behavior_filename && <span title={source.behavior_sha256}>{source.behavior_filename} · {source.behavior_sha256?.slice(0, 12)}</span>}
    </div>
  </article>;
}

function Monitor({ sources, models, selection, select, api, canWrite, refresh, refreshModels, notice, notify, onError }) {
  const [layout, setLayout] = useState("grid");
  const [sourceMode, setSourceMode] = useState("rtsp");
  const [rtspMode, setRtspMode] = useState("onvif");
  const [onvifProfiles, setOnvifProfiles] = useState([]);
  const [addFeedback, setAddFeedback] = useState(null);
  const [settings, setSettings] = useState(initialSettings);
  const [attachedBehavior, setAttachedBehavior] = useState(null);
  const defaultChosen = useRef(false);
  const settingsSource = useRef(null);
  const [display, setDisplay] = useState(initialDisplay);
  const [pending, setPending] = useState(false);
  const [devices, setDevices] = useState([]);
  const [webcams, setWebcams] = useState({});
  // webcams는 타일을 다시 그릴 때 필요한 영상이고, streams는 장치를 해제할 때 쓰는 정보다.
  // 페이지를 떠날 때도 최신 종료 함수를 찾을 수 있도록 장치별로 보관한다.
  const streams = useRef(new Map());
  const mounted = useRef(true);
  const all = sources.map((source) => ({ ...source, stream: webcams[source.id] }));
  const chosen = all.find((source) => source.id === selection) ?? all[0];
  // 집중 화면에서는 현재 채널만 상세 이미지 대상으로 지정한다. 여러 영상이 보이는 화면은 모든 실행 채널을 지정한다.
  const snapshots = useSnapshots(sources, api, layout === "focus" ? chosen?.id : null);
  const configured = configuredSettings(models);
  const newSourceSettings = settings;

  const cascade = layout === "cascade" && all.length > 1;
  const media = navigator.mediaDevices;

  useEffect(() => {
    if (chosen) {
      // 주기적으로 목록을 조회하면 같은 소스도 매번 새 객체로 들어온다. 설정 패널을
      // 다시 채우는 시점을 제한해 사용자가 편집 중인 임곗값이 덮어써지지 않게 한다.
      const key = chosen.id + ":" + (chosen.run_id || "") + ":" + Boolean(configured);
      if (settingsSource.current !== key && chosen.behavior_model) {
        settingsSource.current = key;
        setSettings(settingsForSource(chosen, models));
      }
      return;
    }
    settingsSource.current = null;
    if (defaultChosen.current || !models.length) return;
    defaultChosen.current = true;
    if (configured) {
      setSettings(configured);
    } else if (models.some((model) => model.name === "human_pose_s")) {
      setSettings((current) => ({ ...current, pose_model: "human_pose_s" }));
    }
  }, [models, chosen]);

  useEffect(() => {
    const current = streams.current;
    mounted.current = true;
    // 웹캠 영상은 브라우저가 공급한다. 페이지가 닫히면 트랙을 멈추고 서버에도
    // 소스 제거를 요청한다. 서버가 직접 수신하는 RTSP는 이 목록에 들어가지 않는다.
    const release = () => {
      for (const [id, { stop }] of current) {
        stop();
        fetch("/api/v1/cameras/" + id, {
          method: "DELETE", headers: { "X-CCTV-Request": "1" }, keepalive: true,
        }).catch(() => {});
      }
      current.clear();
    };
    window.addEventListener("pagehide", release);
    return () => {
      mounted.current = false;
      window.removeEventListener("pagehide", release);
      release();
    };
  }, []);

  useEffect(() => {
    if (sourceMode !== "webcam" || !media?.enumerateDevices) return;
    let cancelled = false;
    const updateDevices = () => media.enumerateDevices().then((list) => {
      if (!cancelled) setDevices(list.filter((device) => device.kind === "videoinput"));
    }).catch(() => {});
    updateDevices();
    media.addEventListener("devicechange", updateDevices);
    return () => { cancelled = true; media.removeEventListener("devicechange", updateDevices); };
  }, [sourceMode, media]);

  function stopWebcam(id) {
    streams.current.get(id)?.stop();
    streams.current.delete(id);
    setWebcams((current) => {
      const remaining = { ...current };
      delete remaining[id];
      return remaining;
    });
  }

  async function removeSource(id) {
    setPending(true);
    try {
      await api("/cameras/" + id, undefined, "DELETE");
      stopWebcam(id);
      await refresh();
      notify("영상 소스를 제거했습니다.");
    } catch (error) { onError(error); }
    finally { setPending(false); }
  }

  async function addWebcam(deviceId) {
    if (!media?.getUserMedia) throw new Error("웹캠은 HTTPS 또는 localhost에서 사용할 수 있습니다.");
    let stream;
    try {
      stream = await media.getUserMedia({ video: deviceId ? { deviceId: { exact: deviceId } } : true, audio: false });
    } catch (error) {
      throw new Error(({ NotAllowedError: "브라우저 또는 운영체제에서 카메라 권한을 허용하세요.",
        NotFoundError: "사용 가능한 웹캠을 찾을 수 없습니다.",
        NotReadableError: "웹캠을 열 수 없습니다. 다른 앱에서 사용 중인지 확인하세요.",
        OverconstrainedError: "선택한 웹캠을 찾을 수 없습니다. 다시 선택하세요.",
      })[error.name] || "웹캠을 열 수 없습니다.");
    }
    const track = stream.getVideoTracks()[0];
    // 기본 장치와 목록에서 선택한 장치가 실제로 같은 웹캠일 수 있다.
    // 권한 승인 뒤 브라우저가 열어 준 트랙의 식별자를 우선해 중복을 검사한다.
    const deviceKey = track.getSettings().deviceId || deviceId || "default";
    // 등록과 전송이 모두 시작된 뒤부터 streams가 장치 해제를 맡는다.
    // 그 전에 화면을 떠나거나 등록이 실패하면 finally에서 직접 트랙을 닫는다.
    let attached = false;
    try {
      if (!mounted.current) return;
      if ([...streams.current.values()].some((item) => item.deviceKey === deviceKey)) {
        throw new Error("이미 연결된 웹캠입니다.");
      }
      const name = (track.label || "웹캠").slice(0, 108) + " · " + Date.now().toString(36);
      const source = await api("/cameras/webcam", { name, settings: newSourceSettings });
      if (!mounted.current) {
        await api("/cameras/" + source.id, undefined, "DELETE").catch(() => {});
        return;
      }
      streams.current.set(source.id, { deviceKey, stop: startWebcamFeed(source.id, stream, onError) });
      attached = true;
      track.addEventListener("ended", () => {
        stopWebcam(source.id);
        api("/cameras/" + source.id, undefined, "DELETE").then(refresh).catch(onError);
        notify("웹캠 연결이 종료되었습니다.");
      }, { once: true });
      setWebcams((current) => ({ ...current, [source.id]: stream }));
      await refresh();
      select(source.id);
      notify("웹캠 분석을 요청했습니다.");
    } finally {
      if (!attached) stream.getTracks().forEach((item) => item.stop());
    }
    media.enumerateDevices().then((list) => {
      if (mounted.current) setDevices(list.filter((device) => device.kind === "videoinput"));
    }).catch(() => {});
  }

  async function add(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const { name, video, url, device, ip, port, path, camera_username, camera_password, profile } =
      Object.fromEntries(new FormData(form));
    setPending(true);
    setAddFeedback(null);
    try {
      if (sourceMode === "webcam") {
        await addWebcam(device);
      } else {
        let source;
        if (sourceMode === "rtsp" && rtspMode === "onvif") {
          if (!window.isSecureContext) throw new Error("카메라 계정 입력에는 로컬 접속 또는 HTTPS가 필요합니다.");
          const connection = { ip: ip.trim(), port: port ? Number(port) : null,
            camera_username: camera_username.trim(), camera_password };
          // 첫 제출에서는 카메라가 제공하는 스트림 목록만 조회한다. 사용자가 프로필을
          // 선택해 다시 제출할 때 서비스와 토큰을 보내 실제 소스와 분석 작업을 만든다.
          if (!onvifProfiles.length) {
            const { profiles } = await api("/cameras/onvif/discover", connection);
            setOnvifProfiles(profiles);
            setAddFeedback({ message: "ONVIF 조회 성공. 스트림을 선택해 실제 영상 연결을 확인하세요.", error: false });
            return;
          }
          const selected = onvifProfiles[Number(profile)];
          source = await api("/cameras/onvif", { ...connection, service: selected.service, token: selected.token,
            name: name.trim() || "IP 카메라 " + ip.trim(), settings: newSourceSettings });
          setOnvifProfiles([]);
        } else if (sourceMode === "rtsp" && rtspMode === "direct") {
          if (camera_password && !window.isSecureContext) {
            throw new Error("카메라 계정 입력에는 로컬 접속 또는 HTTPS가 필요합니다.");
          }
          source = await api("/cameras/rtsp/direct", {
            name: name.trim() || "IP 카메라 " + ip.trim(),
            ip: ip.trim(), port: Number(port), path: path.trim(),
            camera_username: camera_username.trim() || null, camera_password: camera_password || null,
            settings: newSourceSettings,
          });
        } else if (sourceMode === "rtsp") {
          const address = url.trim();
          const host = address.startsWith("rtsp://") ? new URL(address).hostname : address;
          source = await api("/cameras/rtsp", { name: name.trim() || "IP 카메라 " + host,
            url: address, settings: newSourceSettings });
        } else {
          source = await api("/cameras/upload?" + new URLSearchParams({ name, filename: video.name, ...newSourceSettings }), video);
        }
        form.reset();
        await refresh();
        select(source.id);
        setAddFeedback({ message: "등록했습니다. 분석 대기열에서 시작됩니다.", error: false });
        notify("영상 소스를 등록하고 분석을 요청했습니다.");
      }
    } catch (error) {
      if (mounted.current) {
        setAddFeedback({ message: error.message, error: true });
        if (error.status === 401) onError(error);
      }
    }
    finally { if (mounted.current) setPending(false); }
  }
  async function analyze(event) {
    event.preventDefault();
    if (!chosen) return;
    if (chosen.source_type === "webcam" && !chosen.stream) {
      notify("이 브라우저에서 웹캠을 추가해 연결하세요.");
      return;
    }
    setPending(true);
    try {
      await api("/cameras/" + chosen.id + "/analysis", settings);
      notify("분석을 요청했습니다. 연결된 워커가 대기열에서 작업을 가져갑니다.");
      await refresh();
    } catch (error) { onError(error); }
    finally { setPending(false); }
  }
  async function attachModel(event, role) {
    const input = event.currentTarget;
    const file = input.files[0];
    if (!file) return;
    setPending(true);
    try {
      const model = await api("/models/" + role + "/upload?" + new URLSearchParams({ filename: file.name }), file);
      // 업로드 응답의 모델 이름을 다음 분석 설정에 반영한다. 실행 중인 워커는
      // 시작할 때 정한 모델과 설정으로 계속 처리하므로 적용하려면 새 실행이 필요하다.
      await refreshModels();
      setSettings((old) => ({ ...old, [role + "_model"]: model.name }));
      if (role === "behavior") setAttachedBehavior({ name: model.name, filename: file.name });
      notify(`${file.name}을 선택했습니다. 기존 영상에 적용하려면 다시 분석을 누르세요.`);
    } catch (error) { onError(error); }
    finally { input.value = ""; setPending(false); }
  }
  return <div className="workspace monitor-workspace">
    <section className="panel viewer">
      <div className="section-heading"><h2>영상 소스</h2>
        <div className="switch layout-buttons" aria-label="영상 배치">
          <button aria-pressed={layout === "grid"} onClick={() => setLayout("grid")}>바둑판 정렬</button>
          <button aria-pressed={layout === "cascade"} onClick={() => setLayout("cascade")}>계단식 정렬</button>
          <button aria-pressed={layout === "focus"} disabled={!chosen} onClick={() => setLayout("focus")}>집중 보기</button>
          {canWrite && <a className="viewer-setup-link" href="#source-setup">소스 추가</a>}
        </div>
      </div>
      <div className={"source-grid" + (cascade ? " cascade" : layout === "focus" ? " focus" : "")}>
        {all.map((source, index) => <SourceTile key={source.id} source={source} selected={source.id === chosen?.id}
          style={cascade ? { "--step": index % 5, "--stack": Math.floor(index / 5) + 1, "--layer": source.id === chosen?.id ? 6 : index % 5 + 1 } : undefined}
          hidden={layout === "focus" && source.id !== chosen?.id}
          onSelect={() => select(source.id)} remove={canWrite ? () => removeSource(source.id) : null}
          rename={canWrite ? async (name) => {
            await api("/cameras/" + source.id, { name }, "PATCH");
            await refresh();
            notify("영상 소스 이름을 변경했습니다.");
          } : null}
          snapshot={snapshots[source.id]} display={display} pending={pending}
          onVideoError={() => notify("영상을 열 수 없습니다. 접속 상태를 확인하세요.")} />)}
        {!all.length && <div className="empty">등록된 영상 소스가 없습니다.</div>}
      </div>
      {cascade && <div className="cascade-picker switch" aria-label="앞으로 가져올 영상">
        {all.map((source) => <button key={source.id} aria-pressed={source.id === chosen?.id}
          onClick={() => select(source.id)}>{source.name}</button>)}
      </div>}
    </section>
    {canWrite && <aside className="controls monitor-setup" id="source-setup" aria-label="영상 등록과 모델 설정">
        <section className="panel">
          <h2>영상 소스 추가</h2>
          <div className="switch source-modes" aria-label="영상 등록 방식">
            {[["rtsp", "IP 카메라"], ["webcam", "웹캠"], ["upload", "영상 파일"]].map(([mode, label]) =>
              <button key={mode} type="button" aria-pressed={sourceMode === mode} disabled={pending} onClick={() => {
                setSourceMode(mode); setOnvifProfiles([]); setAddFeedback(null);
              }}>{label}</button>)}
          </div>
          <form key={sourceMode + ":" + rtspMode} onSubmit={add} onChange={(event) => {
            if (rtspMode === "onvif" && ["ip", "port", "camera_username", "camera_password"].includes(event.target.name)) {
              setOnvifProfiles([]); setAddFeedback(null);
            }
          }}>
            {sourceMode === "upload" && <>
              <label htmlFor="video-file">MP4 영상 · 최대 256 MiB</label>
              <input id="video-file" name="video" type="file" accept=".mp4,video/mp4" required />
            </>}
            {sourceMode === "rtsp" && <>
              <div className="rtsp-modes" role="group" aria-label="IP 카메라 등록 방식">
                {[["onvif", "ONVIF로 자동 찾기", "IP와 계정으로 스트림 검색"],
                  ["direct", "RTSP 직접 입력", "포트와 스트림 경로 지정"],
                  ["registered", "등록된 주소", "서버에 저장된 카메라 주소 사용"]].map(([mode, label, description]) =>
                  <button key={mode} type="button" aria-pressed={rtspMode === mode} disabled={pending} onClick={() => {
                    setRtspMode(mode); setOnvifProfiles([]); setAddFeedback(null);
                  }}>
                    <span>{label}</span><small>{description}</small>
                  </button>)}
              </div>
              {rtspMode === "registered" ? <>
                <label htmlFor="rtsp-url">카메라 IP 또는 RTSP 주소</label>
                <input id="rtsp-url" name="url" type="text" required maxLength={2048} autoComplete="off"
                  spellCheck={false} placeholder="예: 192.168.1.50" />
                <p className="muted">서버에서 승인한 스트림이 하나면 IP만 입력합니다.</p>
              </> : <>
                <label htmlFor="camera-ip">카메라 IP</label>
                <input id="camera-ip" name="ip" maxLength={45} required autoComplete="off" disabled={pending}
                  spellCheck={false} placeholder="예: 172.30.1.61" />
                {rtspMode === "direct" && <>
                  <label htmlFor="camera-port">RTSP 포트</label>
                  <input id="camera-port" name="port" type="number" min={1} max={65535} defaultValue={554} required />
                  <label htmlFor="camera-path">스트림 경로</label>
                  <input id="camera-path" name="path" maxLength={512} defaultValue="/stream1" required />
                </>}
                <label htmlFor="camera-username">카메라 계정 아이디</label>
                <input id="camera-username" name="camera_username" maxLength={128} autoComplete="off"
                  required={rtspMode === "onvif"} disabled={pending} />
                <label htmlFor="camera-password">카메라 계정 비밀번호</label>
                <input id="camera-password" name="camera_password" type="password" maxLength={256} autoComplete="new-password"
                  required={rtspMode === "onvif"} disabled={pending} />
                {rtspMode === "onvif" ? <>
                  <details className="onvif-advanced">
                    <summary>고급 설정</summary>
                    <label htmlFor="onvif-port">ONVIF 서비스 포트</label>
                    <input id="onvif-port" name="port" type="number" min={1} max={65535}
                      placeholder="자동" disabled={pending} />
                  </details>
                  {onvifProfiles.length > 0 && <>
                    <label htmlFor="onvif-profile">영상 스트림</label>
                    <select id="onvif-profile" name="profile" disabled={pending}>
                      {onvifProfiles.map((stream, index) => <option key={stream.service + ":" + stream.token} value={index}>
                        {stream.name}{stream.width && stream.height ? " · " + stream.width + "×" + stream.height : ""}
                      </option>)}
                    </select>
                  </>}
                </> : <p className="muted">인증을 쓰지 않는 카메라는 두 계정 칸을 비워 둡니다.</p>}
              </>}
            </>}
            {sourceMode === "webcam" ? <>
              <label htmlFor="webcam-device">이 기기의 카메라</label>
              <select id="webcam-device" name="device">
                <option value="">기본 웹캠</option>
                {devices.filter((device) => device.deviceId).map((device, index) =>
                  <option key={device.deviceId} value={device.deviceId}>{device.label || "웹캠 " + (index + 1)}</option>)}
              </select>
              <p className="muted">브라우저의 카메라 권한을 허용하세요.</p>
            </> : <>
              <label htmlFor="source-name">표시 이름</label>
              <input id="source-name" name="name" maxLength={120}
                placeholder={sourceMode === "rtsp" ? "비우면 IP로 이름 지정" : "예: 매장 입구"}
                required={sourceMode !== "rtsp"} />
            </>}
            <button className="primary" disabled={pending}>{pending ? "처리 중…" :
              sourceMode === "webcam" ? "웹캠 연결" : sourceMode === "rtsp"
                ? (rtspMode === "onvif" ? (onvifProfiles.length ? "영상 확인 및 등록" : "스트림 찾기") : "CCTV 연결")
                : "영상 등록 및 테스트"}</button>
            {addFeedback && <p className={addFeedback.error ? "form-error" : "muted"}
              role={addFeedback.error ? "alert" : "status"}>{addFeedback.message}</p>}
          </form>
        </section>
        <AnalysisSettings {...{ settings, setSettings, models, chosen, pending, attachedBehavior }} apply={analyze}
          attachBehavior={canWrite ? (event) => attachModel(event, "behavior") : null}
          attachPose={canWrite ? (event) => attachModel(event, "pose") : null} />
    </aside>}
    <aside className="monitor-inspector" aria-label="표시 옵션과 분석 통계">
      {canWrite && <DisplaySettings {...{ display, setDisplay }} />}
      <AnalysisStats {...{ sources, snapshots }} />
      <p className="monitor-notice" role="status">{notice}</p>
    </aside>
  </div>;
}

function Records({ sources, api, revision, canWrite, onError, notify, refresh, openStorage }) {
  const [camera, setCamera] = useState("");
  const [method, setMethod] = useState("");
  const [events, setEvents] = useState([]);
  const [selected, setSelected] = useState(null);
  const [loading, setLoading] = useState(true);
  const [more, setMore] = useState(false);
  const [decision, setDecision] = useState("needs_review");
  const [saving, setSaving] = useState(false);
  const [seek, setSeek] = useState(0);
  const [selecting, setSelecting] = useState(false);
  const [checked, setChecked] = useState(new Set());
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState("");
  const generation = useRef(0);
  const event = events.find((entry) => entry.id === selected);

  // 필터 변경과 다음 페이지 요청이 겹치면 나중에 보낸 요청이 먼저 끝날 수 있다.
  // 가장 최근 요청만 목록과 로딩 상태를 바꾸도록 요청마다 번호를 매긴다.
  const load = useCallback(async (cursor) => {
    const sequence = ++generation.current;
    setLoading(true);
    const params = new URLSearchParams({ limit: "50" });
    if (camera) params.set("camera_id", camera);
    if (method) params.set("method", method);
    if (cursor) {
      // 여러 사건의 감지 시각이 같아도 페이지 경계에서 빠지지 않도록
      // 서버의 정렬 기준과 같은 순서로 시각과 사건 ID를 함께 전달한다.
      params.set("before", cursor.detected_at);
      params.set("before_id", cursor.id);
    }
    try {
      const rows = await api("/events?" + params);
      if (sequence !== generation.current) return;
      setEvents((old) => cursor ? [...old, ...rows] : rows);
      setMore(rows.length === 50);
    } catch (error) {
      if (sequence === generation.current) onError(error);
    } finally {
      if (sequence === generation.current) setLoading(false);
    }
  }, [api, camera, method, onError]);

  useEffect(() => {
    load();
    return () => { generation.current += 1; };
  }, [load, revision]);

  function choose(entry) {
    setSelected(entry.id);
    setDecision(entry.decision || "needs_review");
    setSeek((old) => old + 1);
  }

  async function review(submit) {
    submit.preventDefault();
    if (!event) return;
    setSaving(true);
    try {
      const saved = await api("/events/" + event.id + "/reviews", { decision });
      setEvents((rows) => rows.map((row) => row.id === event.id ? { ...row, decision: saved.decision } : row));
      notify("검토 결과를 저장했습니다.");
    } catch (error) { onError(error); }
    finally { setSaving(false); }
  }

  function toggleEvent(id) {
    setChecked((previous) => {
      const next = new Set(previous);
      if (next.has(id)) next.delete(id);
      else if (next.size < 100) next.add(id);
      return next;
    });
  }

  async function deleteEvents() {
    setDeleteError("");
    setSaving(true);
    try {
      // 삭제가 성공한 뒤 진행 중이던 목록 요청을 무효화한다. 삭제 전 응답이 늦게
      // 도착해도 방금 지운 사건을 다시 표시하지 않는다.
      await api("/events/delete", { event_ids: [...checked] }, "POST");
      generation.current += 1;
      setLoading(false);
      setEvents((rows) => rows.filter((row) => !checked.has(row.id)));
      setSelected((id) => checked.has(id) ? null : id);
      setChecked(new Set());
      setSelecting(false);
      setDeleting(false);
      notify(`선택한 사건 ${checked.size}건을 삭제했습니다.`);
      await refresh();
    } catch (error) {
      setDeleteError(error.message);
      if (error.status === 401) onError(error);
    }
    finally { setSaving(false); }
  }

  return <div className="workspace records">
    <section className="panel timeline" aria-label="감지된 사건">
      <div className="section-heading"><h2>감지된 사건</h2>
        <div className="switch">
          <button disabled={loading || saving} onClick={() => load()}>새로고침</button>
          {canWrite && <button type="button" onClick={() => {
            setSelecting((value) => !value);
            setChecked(new Set());
          }}>{selecting ? "선택 취소" : "삭제"}</button>}
          {selecting && <button className="danger" disabled={!checked.size || saving}
            onClick={() => { setDeleteError(""); setDeleting(true); }}>선택 삭제 ({checked.size})</button>}
        </div>
      </div>
      <div className="filters">
        <label>영상 소스<select value={camera} onChange={(e) => { setCamera(e.target.value); setSelected(null); setChecked(new Set()); }}>
          <option value="">전체 소스</option>{sources.map((source) => <option key={source.id} value={source.id}>{source.name}</option>)}
        </select></label>
        <label>판정 방식<select value={method} onChange={(e) => { setMethod(e.target.value); setSelected(null); setChecked(new Set()); }}>
          <option value="">전체 방식</option>{Object.entries(methods).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
        </select></label>
      </div>
      <div aria-busy={loading}>
        {events.map((entry) => {
          const content = <>
            <strong>{types[entry.event_type] || entry.event_type}</strong>
            <small>{entry.camera_name} · {position(entry.source_time_ms)} · {methods[entry.detection_method]}</small>
            {entry.kakao_status && <small>카카오톡 · {({
              queued: "대기", delivering: "발송 중", retry_wait: "재시도 대기",
              sent: "발송 완료", failed: "발송 실패", cancelled: "발송 취소",
            })[entry.kakao_status]}</small>}
          </>;
          return selecting ? <label className="event event-select" key={entry.id}>
            <input type="checkbox" checked={checked.has(entry.id)} onChange={() => toggleEvent(entry.id)}
              disabled={saving || (checked.size >= 100 && !checked.has(entry.id))} />
            <span>{content}</span>
          </label> : <button className="event" key={entry.id} aria-current={entry.id === selected}
            onClick={() => choose(entry)}>{content}</button>;
        })}
        {!events.length && <p className="empty">{loading ? "사건을 불러오는 중…" : "조건에 맞는 사건이 없습니다."}</p>}
      </div>
      {more && <button disabled={loading} onClick={() => load(events.at(-1))}>이전 사건 더 보기</button>}
    </section>
    <section className="panel playback">
      <h2>{event ? types[event.event_type] || event.event_type : "영상 재생"}</h2>
      {event ? <>
        <p className="muted">{methods[event.detection_method]} · {position(event.source_time_ms)}
          {event.model_score != null && " · 모델 점수 " + Math.round(event.model_score * 100) + "%"}
          {event.behavior_threshold != null && event.event_threshold != null &&
            " · 모델 사건 기준 " + Math.round(Math.max(event.behavior_threshold, event.event_threshold) * 100) + "%" +
            (event.detection_method === "rule" ? " (규칙에 미적용)" : "")}
          {event.evidence?.reason && " · " + ({ pos_timeout: "POS 영역 미경유", track_lost: "트랙 소실",
            article_disappeared_near_hip: "손과 함께 이동한 물체가 골반 주변에서 가려짐",
            article_disappeared_inside_bag: "손에서 가방 안쪽까지 이동한 상품이 가방에서 가려짐" })[event.evidence.reason]}
        </p>
        {event.media_id ? <Video key={seek} mediaId={event.media_id}
          time={event.media_kind === "clip" ? 0 : event.source_time_ms}
          onError={() => notify("영상을 열 수 없습니다. 접속 상태를 확인하세요.")} /> :
          <p className="empty">연결된 영상이 없습니다. 방금 감지된 사건은 잠시 후 새로고침하세요.</p>}
        <p className="muted">검토 상태 · {reviews[event.decision] || "미검토"}</p>
        {canWrite && <form className="review-form" onSubmit={review}>
          <label htmlFor="decision">검토 결과</label>
          <select id="decision" value={decision} onChange={(e) => setDecision(e.target.value)}>
            {Object.entries(reviews).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
          </select>
          <button disabled={saving}>저장</button>
        </form>}
        {canWrite && <div className="record-actions">
          <button onClick={openStorage}>영상 용량 정리</button>
        </div>}
      </> : <p className="muted">목록에서 사건을 선택하세요.</p>}
    </section>
    {deleting && <DeleteDialog title="선택한 사건을 정말 삭제하시겠습니까?" busy={saving}
      onCancel={() => setDeleting(false)} onConfirm={deleteEvents}>
      <p>선택한 사건 {checked.size}건과 해당 사건의 전용 영상 클립이 삭제됩니다. 업로드 원본은 유지됩니다.</p>
      {deleteError && <p className="form-error" role="alert">{deleteError}</p>}
    </DeleteDialog>}
  </div>;
}

function Dashboard({ user, logout }) {
  const [tab, setTab] = useState("monitor");
  const [sources, setSources] = useState([]);
  const [models, setModels] = useState([]);
  const [selection, setSelection] = useState(null);
  const [revision, setRevision] = useState(0);
  const [notice, setNotice] = useState("");
  const [kakao, setKakao] = useState(null);
  const [kakaoStatusFailed, setKakaoStatusFailed] = useState(false);
  const [kakaoPending, setKakaoPending] = useState(false);
  const generation = useRef(0);
  const api = request;
  const onError = useCallback((error) => {
    if (error.status === 401) logout(error.message);
    else setNotice(error.message);
  }, [logout]);
  const refresh = useCallback(async () => {
    const sequence = ++generation.current;
    const rows = await api("/cameras");
    if (sequence !== generation.current) return;
    setSources(rows);
    setSelection((old) => rows.some((source) => source.id === old) ? old : rows[0]?.id ?? null);
  }, [api]);

  useEffect(() => {
    // 소스 목록은 대기·실행·종료 전환을 확인하는 용도다. 영상과 관절은
    // useSnapshots에서 별도 주기로 요청하므로 이 타이머가 화면 FPS를 결정하지 않는다.
    const poll = () => refresh().catch(onError);
    poll();
    api("/models").then(setModels).catch(onError);
    const timer = setInterval(poll, 1500);
    return () => { clearInterval(timer); generation.current += 1; };
  }, [refresh, api, onError]);

  const canWrite = user.role === "owner";
  const refreshKakao = useCallback(() => {
    setKakaoStatusFailed(false);
    return api("/kakao/status").then(setKakao).catch((error) => {
      setKakao(null);
      setKakaoStatusFailed(true);
      onError(error);
    });
  }, [api, onError]);
  useEffect(() => {
    if (!canWrite) return;
    refreshKakao();
    const url = new URL(window.location.href);
    const result = url.searchParams.get("kakao");
    if (!result) return;
    const messages = {
      connected: "카카오톡 나에게 보내기 계정을 연결했습니다.",
      cancelled: "카카오 로그인이 취소되었습니다.",
      expired: "카카오 로그인 요청이 만료되었습니다. 다시 시도하세요.",
      permission: "카카오톡 메시지 전송 동의가 필요합니다.",
      linked_elsewhere: "다른 관제 계정에 이미 연결된 카카오 계정입니다.",
      failed: "카카오 연결에 실패했습니다. 서버의 앱 키, 시크릿, 콜백 주소를 확인하세요.",
    };
    if (messages[result]) setNotice(messages[result]);
    url.searchParams.delete("kakao");
    window.history.replaceState(null, "", url);
  }, [canWrite, refreshKakao]);

  async function connectKakao() {
    setKakaoPending(true);
    try {
      const { url } = await api("/kakao/login", undefined, "POST");
      window.location.assign(url);
    } catch (error) {
      onError(error);
      setKakaoPending(false);
    }
  }

  async function disconnectKakao() {
    setKakaoPending(true);
    try {
      await api("/kakao/logout", undefined, "POST");
      setKakao((current) => current && { ...current, connected: false, nickname: null });
      setNotice("카카오톡에서 로그아웃했습니다. 관제실은 계속 사용할 수 있습니다.");
    } catch (error) {
      onError(error);
    } finally {
      setKakaoPending(false);
    }
  }

  return <>
    <header className="topbar">
      <span className="brand"><span className="brand-mark" aria-hidden="true">◉</span> 매장 영상 관제</span>
      <nav aria-label="화면 선택">
        <button className="tab" aria-pressed={tab === "monitor"} onClick={() => setTab("monitor")}>영상 관제</button>
        <button className="tab" aria-pressed={tab === "records"} onClick={() => setTab("records")}>사건 기록</button>
        <button className="tab" aria-pressed={tab === "storage"} onClick={() => setTab("storage")}>저장 공간</button>
      </nav>
      <div id="account">
        {canWrite && <div className="kakao-control">
          <div className="kakao-connection" role="status">
            <strong className={kakao?.connected ? "connected" : ""}>
              {kakao?.connected ? "카카오톡 로그인됨" : kakaoStatusFailed ? "카카오톡 로그인 확인 실패" :
                kakao ? "카카오톡 로그아웃 상태" : "카카오톡 로그인 확인 중"}
            </strong>
            {kakao?.connected && <span className="kakao-nickname" title={kakao.nickname || undefined}>
              {kakao.nickname || "닉네임 동의 필요"}
            </span>}
            {kakao?.connected && !kakao.delivery_configured &&
              <span className="kakao-delivery-setup">알림 발송 주소 미설정</span>}
          </div>
          {kakao?.connected ? (
            <button className="quiet" onClick={disconnectKakao} disabled={kakaoPending}>카카오톡 로그아웃</button>
          ) : kakao?.allowed && kakao.configured && (
            <button className="quiet" onClick={connectKakao} disabled={kakaoPending}>카카오톡 로그인</button>
          )}
        </div>}
        <span id="user-name">{user.display_name}</span>
        <button className="quiet" onClick={() => api("/auth/logout", undefined, "POST").then(() => logout()).catch(onError)}>로그아웃</button>
      </div>
    </header>
    <main>
      <div className="heading"><div><h1>{({ monitor: "영상 관제", records: "사건 기록", storage: "저장 공간" })[tab]}</h1>
        <p className="muted">{({ monitor: "영상 소스를 선택하고 감지 결과를 확인하세요.", records: "사건 시점으로 이동하고 판정 결과를 검토하세요.", storage: "필요 없는 영상과 사건을 정리해 저장 용량을 확보하세요." })[tab]}</p></div>
        <button onClick={() => {
          setNotice("");
          refresh().catch(onError);
          if (canWrite) refreshKakao();
          setRevision((old) => old + 1);
        }}>새로고침</button>
      </div>
      <div className="metrics" aria-label="분석 상태">
        <div className="panel metric"><span>등록 소스</span><strong>{sources.length}</strong></div>
        <div className="panel metric"><span>대기·분석 중</span><strong>{sources.filter((source) => active.has(source.status)).length}</strong></div>
        <div className="panel metric"><span>최근 실행의 감지 사건</span><strong>{sources.reduce((total, source) => total + source.event_count, 0)}</strong></div>
      </div>
      <div hidden={tab !== "monitor"}>
        <Monitor {...{ sources, models, selection, api, canWrite, refresh, notice, onError }} select={setSelection} notify={setNotice}
          refreshModels={async () => setModels(await api("/models"))} />
      </div>
      {tab === "records" && <Records {...{ sources, api, revision, canWrite, onError, refresh }} notify={setNotice} openStorage={() => setTab("storage")} />}
      {tab === "storage" && <Storage {...{ api, revision, canWrite, onError, refresh }} notify={setNotice} />}
      {tab !== "monitor" && <p id="status" role="status">{notice}</p>}
    </main>
  </>;
}

function App() {
  const [session, setSession] = useState(null);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const logout = useCallback((reason = "") => { setSession(null); setMessage(reason); }, []);
  const [checking, setChecking] = useState(true);
  useEffect(() => {
    // 새로고침해도 기존 로그인 세션이 남아 있을 수 있다. 서버 확인이 끝날 때까지
    // 로그인 폼을 보류하고, 세션이 없는 401 응답은 첫 방문으로 처리한다.
    request("/auth/me").then(setSession).catch((error) => {
      if (error.status !== 401) setMessage(error.message);
    }).finally(() => setChecking(false));
  }, []);

  async function login(action, fields) {
    setBusy(true);
    setMessage("");
    try {
      setSession(await request("/auth/" + action, fields));
    } catch (error) { setMessage(error.message); }
    finally { setBusy(false); }
  }
  if (session) return <Dashboard user={session} logout={logout} />;
  return <>
    <header className="topbar"><span className="brand"><span className="brand-mark" aria-hidden="true">◉</span> 매장 영상 관제</span></header>
    <main>{checking ? <p role="status">로그인 상태를 확인하고 있습니다.</p> : <Login onSubmit={login} busy={busy} />}<p id="status" role="status">{message}</p></main>
  </>;
}

createRoot(document.getElementById("root")).render(<App />);
