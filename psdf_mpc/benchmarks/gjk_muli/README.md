# Muli GJK/EPA

MPC의 `gjk` 컨트롤러는 CPU에서 Muli 원본 FP32 구현을 기본으로 사용한다. CasADi에 전달하는 기준 자세와 파라미터 배열은 FP64로 유지한다. 장애물 갱신 시 로봇과 장애물 다각형을 하나의 장면으로 만들고, 각 제어 주기에 예측 구간 전체의 거리와 자세 기울기를 한 번의 C++ 호출로 계산한다. 장애물마다 변 개수가 달라도 원래 순서를 유지한다. 거리가 같을 때는 첫 번째 장애물을 선택한다.

## 빌드

실행할 Python 환경을 활성화한 뒤 저장소의 `psdf_mpc/` 디렉터리에서 다음 명령을 실행한다. CMake 3.19 이상, C++20 컴파일러, Python 개발 헤더, NumPy와 PyTorch에 포함된 pybind11 헤더가 필요하다.

```bash
b=benchmarks/gjk_muli
cmake -S "$b" -B "$b/build" -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$b/build" --parallel 4
```

CMake는 [Muli 9b4d419](https://github.com/Sopiro/Muli/tree/9b4d4193646c69c03c73a8b4d08999556e31d0de)의 소스 압축 파일을 내려받아 SHA-256을 확인한다. 오프라인에서는 같은 버전의 압축을 푼 경로를 첫 번째 CMake 명령에 `-DFETCHCONTENT_SOURCE_DIR_MULI=/path/to/Muli`로 지정한다. [Muli의 MIT 라이선스](MULI_LICENSE.txt)를 포함했다.

빌드 결과는 `models/`에 생성된다. `_gjk_muli32`는 원본 FP32 구현이고, `_gjk_muli64`는 `prepare_fp64.py`로 별도 빌드 디렉터리에 생성한 FP64 구현이다. Python 버전이나 플랫폼이 바뀌면 해당 환경에서 다시 빌드한다.

## 인터페이스

- `models.gjk_muli.make_muli_scene(robot, obstacles, dtype=np.float32)`에 로봇 좌표계의 꼭짓점 배열 `(V, 2)`과 월드 좌표계의 장애물 배열 `(M, E, 2)` 또는 `(E_i, 2)` 배열 목록을 넘긴다. 각 다각형은 반시계 방향의 엄격한 볼록 다각형이어야 한다.
- `scene.query(poses)`는 같은 정밀도의 C 연속 배열 `(B, 3)`을 받아 부호 거리 `(B,)`와 월드 좌표계의 x, y, yaw 기울기 `(B, 3)`를 반환한다. `return_witness=True`로 로봇 쪽 접점 `(B, 2)`도 받을 수 있다.
- `models.gjk_epa.signed_distance(robot_vertices, obstacle_vertices)`는 기존과 같이 월드 좌표계의 두 다각형을 받아 부호 거리, 평행이동 기울기, 로봇 쪽 접점을 반환한다.
