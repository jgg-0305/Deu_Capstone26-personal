/*
 * 영상 시각에 맞는 분석 프레임을 찾는다. 이진 탐색으로 현재 재생 위치를 넘지 않는 최근 결과를 고르고 프레임 간격을 기준으로 오래된 결과를
 * 제외한다.
 */
// 재생 시점보다 뒤의 결과나 너무 오래된 결과를 현재 화면에 붙이지 않는다.
export function frameAt(frames, time) {
  let low = 0;
  let high = frames.length;
  // time과의 비교에 1ms 여유를 둬 초 단위 재생 시각을 변환할 때의 반올림을 흡수한다.
  // 탐색이 끝나면 low는 허용 시각보다 늦은 첫 위치이고, 그 직전이 표시 후보다.
  while (low < high) {
    const mid = (low + high) >>> 1;
    if (frames[mid].time_ms <= time + 1) low = mid + 1;
    else high = mid;
  }
  const frame = frames[low - 1];
  if (!frame) return null;
  const next = frames[low];
  // 3 FPS 영상의 프레임은 333ms 동안 보인다. 실제 영상 시각 간격까지 결과를 유지한다.
  // 새 메타데이터는 검출 간격을 포함한 유효 시간을 제공한다.
  const duration = frame.frame_duration_ms ?? (next ? next.time_ms - frame.time_ms : 220);
  return time - frame.time_ms <= duration + 1 ? frame : null;
}
