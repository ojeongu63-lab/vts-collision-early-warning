"""사례 데이터 익명화 — 공개 케이스 스터디에 넣기 전에 배를 알아볼 수 있는 값과 사건 시각을 지운다.

지우는 것: 평가 세션 이름, 사건 시각(tstar), 선박코드, 톤수, 정확한 길이(5m 단위로 뭉갬).
남기는 것: 사건 시각을 0 으로 한 상대 시간(분)·원점 기준 상대 좌표(m)의 궤적, 해안선(공공데이터), 거리·등급 구간.
표준 라이브러리만 쓴다(공개 전 검사 시험이 무거운 의존성 없이 돌도록).
"""
import copy

DROP = ("session", "tstar", "note")
NOTE = "시간은 최근접 순간을 0 으로 한 분, 좌표는 두 배 궤적 중심을 원점으로 한 m. 배 이름·크기는 익명화."


def _info(raw_info: dict, label: str) -> dict:
    return {"name": label, "type": raw_info["type"], "loa_approx": int(round(raw_info["loa"] / 5) * 5)}


def anonymize_case(raw: dict, label_a: str, label_b: str) -> dict:
    out = {k: copy.deepcopy(v) for k, v in raw.items() if k not in DROP and not k.endswith("_info")}
    out["note"] = NOTE
    out["A_info"] = _info(raw["A_info"], label_a)
    out["B_info"] = _info(raw["B_info"], label_b)
    return out
