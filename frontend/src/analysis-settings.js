/*
 * 새 소스의 기본 설정과 기존 실행에서 복원할 설정을 결정한다. 은퇴한 모델은 선택을 복원할 때 걸러내고, 프리셋을 적용할 때 선택한 행동
 * 가중치를 보존한다.
 */
export const initialSettings = {
  behavior_model: "behavior", pose_model: "human_pose", resolution: 480, detection_interval: 1,
  detection_confidence: 0.4, threshold: 0.9, event_threshold: 0.9, max_age: 30,
};

export function configuredSettings(models) {
  const pose = models.find((model) => model.role === "pose" && model.is_default);
  const behavior = models.find((model) => model.role === "behavior" && model.is_default);
  if (!pose && !behavior) return null;
  return {
    ...initialSettings,
    pose_model: pose?.name ?? initialSettings.pose_model,
    behavior_model: behavior?.name ?? initialSettings.behavior_model,
    detection_confidence: pose?.name === "human_pose_m" ? 0.6 : initialSettings.detection_confidence,
  };
}

export function settingsForSource(source, models = []) {
  // 재분석 화면은 마지막 실행의 설정을 출발점으로 삼는다. 이전 버전에서 기록하지
  // 않은 항목은 initialSettings에 남아 있는 기본값으로 채운다.
  const config = source.config_snapshot || {};
  const settings = { ...initialSettings };
  for (const key of Object.keys(settings)) {
    if (config[key] != null) settings[key] = config[key];
  }
  // 실행 기록의 behavior_threshold가 새 작업 요청의 threshold에 대응한다.
  // 사건 저장 기준인 event_threshold는 별개의 설정으로 유지한다.
  settings.threshold = config.behavior_threshold ?? settings.threshold;
  settings.behavior_model = source.behavior_model || settings.behavior_model;
  settings.pose_model = source.pose_model || settings.pose_model;
  const configured = configuredSettings(models);
  if (configured && !models.some((model) => model.name === settings.behavior_model)) {
    settings.behavior_model = configured.behavior_model;
  }
  // 이전 포즈 모델을 더 이상 선택할 수 없을 때는 대체 모델에 맞는 사람 검출 기준도
  // 함께 가져온다. 행동과 사건 임곗값은 이 과정에서 바꾸지 않는다.
  if (configured && !models.some((model) => model.name === settings.pose_model)) {
    settings.pose_model = configured.pose_model;
    settings.detection_confidence = configured.detection_confidence;
  }
  return settings;
}

export function settingsPreset(current, hasPoseS, demo = false) {
  return {
    ...initialSettings,
    behavior_model: current.behavior_model,
    pose_model: current.pose_model === "human_pose_m" ? current.pose_model : hasPoseS ? "human_pose_s" : "human_pose",
    detection_confidence: demo ? 0.9 : current.pose_model === "human_pose_m" ? 0.6 : initialSettings.detection_confidence,
  };
}

export function mediumPoseSettings(current) {
  return { ...current, pose_model: "human_pose_m", detection_confidence: 0.6 };
}
