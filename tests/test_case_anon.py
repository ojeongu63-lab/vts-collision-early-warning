"""케이스 스터디 사례 데이터 익명화 — 배를 알아볼 수 있는 값(선박코드·톤수·정확한 길이)과 사건 시각을 지운다."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs/case-study"))

from anon import anonymize_case  # noqa: E402

RAW = {
    "session": "session_9", "tstar": 1700000000, "note": "시각은 원본 KST.",
    "A": [[-1.0, 0, 0, 5.0, 90], [0.0, 10, 5, 5.1, 91]],
    "B": [[-1.0, 100, 0, 7.0, 270]],
    "A_info": {"code": "FAKE_A", "type": "예선(도선)", "loa": 36.0, "gt": 312.0},
    "B_info": {"code": "FAKE_B", "type": "일반 화물선", "loa": 56.0, "gt": 460.0},
    "coast": [[[0, 0], [1, 1]]], "dist": [[-1.0, 0.5]], "dcpa": [[-1.0, 0.1]], "tcpa": [[-1.0, 3.0]],
    "r": [[-1.0, 0.9]], "model": [[-15.0, 0.0, 2]], "label": [[-12.0, 0.0, 3]], "cv": [[-5.0, 0.0, 1]],
}


def test_removes_ids_and_time():
    out = anonymize_case(RAW, "예선 A", "화물선 B")
    assert "session" not in out and "tstar" not in out
    text = json.dumps(out, ensure_ascii=False)
    assert "FAKE_A" not in text and "FAKE_B" not in text and "312" not in text and "1700000000" not in text
    assert out["A_info"] == {"name": "예선 A", "type": "예선(도선)", "loa_approx": 35}
    assert out["B_info"] == {"name": "화물선 B", "type": "일반 화물선", "loa_approx": 55}


def test_tracks_unchanged():
    out = anonymize_case(RAW, "예선 A", "화물선 B")
    for k in ("A", "B", "coast", "dist", "dcpa", "tcpa", "r", "model", "label", "cv"):
        assert out[k] == RAW[k]


def test_input_not_mutated():
    before = json.dumps(RAW, sort_keys=True)
    anonymize_case(RAW, "예선 A", "화물선 B")
    assert json.dumps(RAW, sort_keys=True) == before
