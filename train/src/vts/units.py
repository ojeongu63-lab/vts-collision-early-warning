"""단위 규약 — 계산은 SI, 저장·표시는 해사 단위.

파이프라인 안의 기하 계산(위치 x/y, 속도벡터 vx/vy, KD-tree 반경)은 미터·m/s 로 합니다.
위경도를 로컬 ENU 미터로 바꿔 벡터 연산을 하는 것이 해사 소프트웨어의 표준이고,
여기서 nm 으로 바꿔 얻는 것이 없습니다.

파이프라인 **밖으로 나오는 값**(저장 컬럼, 학습 피처, 리포트, 화면)은 해사 단위이며
컬럼 이름에 단위 접미사를 붙입니다.

    거리                nm     _nm      rng_nm, dcpa_nm
    속력·접근속도·상대속도  kt     _kt      sog_kt, range_rate_kt, rel_speed_kt
    시간 (TCPA, τ)       분      _min     tcpa_min, tau_min
    방위·침로            deg    _deg     brg_rel_ab (기존 이름은 유지)
    길이 (제원)          m      _m       loa, beam (기존 이름 유지)
    수신 간격            초      _s       gap_before, gap_after
    경보율               건/h

현재 예외(다음 데이터 재생성 때 정리): pairing 이 저장하는 range_rate / rel_speed 와
dataset 피처의 같은 열은 m/s 입니다. 모델 입력은 (x−mu)/sd 라 단위 변환이 선형 배율이면
mu·sd 를 같은 배율로 바꾸는 것으로 재학습 없이 옮길 수 있습니다.
"""

from __future__ import annotations

NM_M = 1852.0             # 1 해리 = 1852 m (국제 해리)
KT_MS = 0.514444          # 1 kt = 0.514444 m/s (= 1852 m / 3600 s)
M_PER_DEG_LAT = 110540.0  # 위도 1도 ≈ 110.54 km (부산 위도대)
M_PER_DEG_LON_EQ = 111320.0  # 적도에서 경도 1도. 실제 경도 폭은 × cos(위도)


def ms_to_kt(v):
    return v / KT_MS


def kt_to_ms(v):
    return v * KT_MS


def m_to_nm(d):
    return d / NM_M


def nm_to_m(d):
    return d * NM_M


def sec_to_min(s):
    return s / 60.0
