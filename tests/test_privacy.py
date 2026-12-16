"""올라가는 파일(git ls-files)에 넣지 않는 것 — 기관 데이터에서 온 식별자와 내부 정보.

- 선박 식별번호(MMSI, 9자리)와 기관 자료의 해시 선박코드 — 문서·예시는 가짜 값(100000001…, ship_01…)만 쓴다
- 사설 IP·홈 폴더 경로·메일 주소 — 예시 주소는 문서용 192.0.2.x 만
- 데이터·모델 파일(.parquet·.pt·.npz …)과 그림 — 그림은 케이스 스터디 캡처(case-study/shot_*.png)만
- 숨길 낱말(.private_words — 한 줄에 하나, git 에 올리지 않는 파일. 없으면 그 시험은 건너뜀)
무거운 의존성 없이 돈다: uv run --no-project --with pytest pytest -q tests
"""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SELF = "tests/test_privacy.py"                    # 패턴 시험의 예시 값이 있어 검사에서 뺀다
LOCKFILE = "uv.lock"                              # 패키지 버전(10.3.2.106)·휠 크기(410594774)는 숫자 검사에서 뺀다

_EDGE = r"0-9A-Za-z_."
MMSI = re.compile(rf"(?<![{_EDGE}])[2-7]\d{{8}}(?![{_EDGE}])")
SHIP_CODE = re.compile(r"\b[A-Z]{2}0[0-9a-f]{5,6}\b")
PRIVATE_IP = re.compile(r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])")
HOME_PATH = re.compile(r"/home/[A-Za-z0-9_.-]+")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

ALLOW = {
    "201000000", "775999999",                     # 선박 MID 범위 경계
    "777777777", "777777456", "999999999",        # 미설정 단말
    "git@github.com",
}
FORBIDDEN_EXT = (".pt", ".npz", ".npy", ".parquet", ".xlsx", ".csv", ".zip", ".data", ".pkl", ".pptx", ".pdf")
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")
ALLOWED_IMAGE = re.compile(r"^case-study/shot_[a-z]+\.png$")


def repo_files() -> list[str]:
    r = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [f for f in r.stdout.split("\n") if f]


def repo_texts() -> list[tuple[str, str]]:
    out = []
    for f in repo_files():
        if f == SELF:
            continue
        try:
            out.append((f, (ROOT / f).read_text(encoding="utf-8")))
        except (UnicodeDecodeError, OSError):
            continue
    return out


def hits(pattern: re.Pattern, skip_lockfile: bool = False) -> list[str]:
    """(파일:줄 앞 4글자…) — 값 전체는 찍지 않는다"""
    out = []
    for f, t in repo_texts():
        if skip_lockfile and f == LOCKFILE:
            continue
        for m in pattern.finditer(t):
            if m.group(0) not in ALLOW:
                out.append(f"{f}:{t[:m.start()].count(chr(10)) + 1} {m.group(0)[:4]}…")
    return out


def private_words() -> list[str]:
    p = ROOT / ".private_words"
    if not p.exists():
        return []
    return [x.strip() for x in p.read_text(encoding="utf-8-sig").split("\n") if x.strip() and not x.strip().startswith("#")]


def test_no_private_words():
    words = private_words()
    if not words:
        pytest.skip(".private_words 가 없어 볼 것이 없음 (CI 에서는 늘 건너뜀)")
    found = [f"{f} ({len(w)}자 낱말)" for f, t in repo_texts() for w in words if w in t]   # 낱말 자체는 찍지 않는다
    assert not found, found


def test_no_mmsi():
    assert not hits(MMSI, skip_lockfile=True)


def test_no_ship_code():
    assert not hits(SHIP_CODE)


def test_no_private_ip():
    assert not hits(PRIVATE_IP, skip_lockfile=True)


def test_no_home_path():
    assert not hits(HOME_PATH)


def test_no_email():
    assert not hits(EMAIL)


def test_no_data_files():
    bad = [f for f in repo_files() if f.lower().endswith(FORBIDDEN_EXT)
           or (f.lower().endswith(IMAGE_EXT) and not ALLOWED_IMAGE.match(f))]
    assert not bad, bad


def test_patterns():
    text = "MMSI 440123456 · 해시 AB0912ab · 10.1.2.3 · /home/kim · kim@corp.example · 201000000 · v2.4.4 · 192.0.2.10"
    assert MMSI.findall(text) == ["440123456", "201000000"]
    assert SHIP_CODE.findall(text) == ["AB0912ab"]
    assert PRIVATE_IP.findall(text) == ["10.1.2.3"]
    assert HOME_PATH.findall(text) == ["/home/kim"]
    assert EMAIL.findall(text) == ["kim@corp.example"]
    assert MMSI.findall("size = 410594774, hash=ab440123456cd, 1.440123456") == ["410594774"]
