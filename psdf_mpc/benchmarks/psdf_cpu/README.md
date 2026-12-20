# PSDF-MPC CPU 쿼리

CPU용 PSDF-MPC는 단일 스레드 C++20 구현으로 전체 예측 구간의 부호 거리와 월드 좌표계 자세 기울기를 한 번에 계산한다. MPC는 FP32를 사용한다. 독립적인 쿼리에는 FP64도 지정할 수 있다.

## 빌드

실행할 Python 환경을 활성화하고 저장소의 `psdf_mpc/` 디렉터리에서 빌드한다. CMake 3.19 이상, C++20 컴파일러, Python 개발 헤더, NumPy 및 PyTorch에 포함된 pybind11 헤더가 필요하다.

```bash
b=benchmarks/psdf_cpu
cmake -S "$b" -B "$b/build" -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$b/build" --parallel 2
```

확장은 `models/_psdf_cpu`에 Python 버전과 플랫폼별 접미사를 붙여 생성한다. 다른 Python 환경에서 실행하려면 그 환경에 맞춰 다시 빌드한다.

## 사용

`psdf` 설정에 `device: cpu`, `backend: cpu`를 지정하면 C++ 경로를 강제한다. `device: cpu`, `backend: auto`는 지원되는 다각형에 C++을 우선 사용하고, 확장을 불러올 수 없거나 형상을 지원하지 않으면 PyTorch로 계산한다. `backend: torch`로 PyTorch 경로를 직접 선택할 수 있다.

```python
import numpy as np
from models.psdf_cpu import make_cpu_scene

robot = np.array([[-.075, -.04], [.075, -.04], [.075, .04], [-.075, .04]])
obstacles = [
    np.array([[1., 0.], [2., 0.], [2., 1.], [1., 1.]]),
    np.array([[-2., 0.], [-1., .5], [-2., 1.]]),
]
scene = make_cpu_scene(robot, obstacles)
poses = np.array([[0., .5, 0.], [1.1, .5, .2]], dtype=np.float32)
distance, gradient = scene.query(poses)
```

로봇 꼭짓점은 로봇 좌표계, 장애물 꼭짓점은 월드 좌표계에서 반시계 방향으로 나열한다. 모든 다각형은 볼록하고 각 변의 길이가 양수여야 한다. 마지막에 시작점을 반복하지 않는다. 장애물은 변 수가 다른 배열의 목록이나 같은 변 수의 배열 `(M, E, 2)`로 입력한다. 세 번째 좌표가 있으면 무시한다.

장면을 만들 때 변 길이와 법선을 계산해 보관한다. 독립적으로 사용할 때는 장애물 좌표가 바뀌면 장면을 새로 만든다. MPC에서는 이를 자동으로 처리한다. `query`는 장면과 같은 정밀도의 C 연속 배열 `(B, 3)`을 받아 거리 `(B,)`와 x, y, yaw 기울기 `(B, 3)`를 반환한다. 거리가 같은 장애물의 기울기는 변 개수에 관계없이 같은 가중치로 평균한다.
