# Plane Stress Disk FEM

2D plane stress FEM을 작은 코드로 확인하기 위한 실험용 프로젝트입니다. 현재 구현은 다음을 포함합니다.

- plane stress 재료행렬
- 3-node CST 삼각요소
- 4-node Q4 사각요소
- sparse global stiffness 조립
- Dirichlet 경계조건 해석
- 극좌표 기반 원판 삼각 메쉬 생성
- 원판 일축 인장 패치 테스트 예제 및 von Mises 시각화

## 실행

필요 패키지는 `numpy`, `scipy`, `matplotlib`입니다.

```powershell
py -m unittest discover -s tests
py examples/disk_uniaxial.py
```

예제를 실행하면 `output/disk_uniaxial.png`가 생성됩니다.

부채꼴 shape function 시각화 예제도 포함했습니다.

```powershell
py examples/sector_shape_functions.py
py examples/annular_sector_demo.py
py examples/solid_annular_sector_demo.py
py examples/compare_q4_annular_sector.py
py examples/compare_h8_solid_sector.py
py examples/compare_lame_pressure_solid.py
py examples/convergence_lame_dof.py
py examples/convergence_lame_stress.py
py examples/summarize_lame_results.py
```

## 예제 해석

`examples/disk_uniaxial.py`는 원판 외곽에 다음 선형 변위장을 가합니다.

```text
u_x = eps0 * x
u_y = -nu * eps0 * y
```

plane stress에서 이 변위장은 균일한 일축 응력 상태를 만듭니다.

```text
sigma_x = E * eps0
sigma_y = 0
tau_xy = 0
```

따라서 내부 자유도 해가 같은 선형 변위장을 재현하는지 확인하기 좋습니다.

## 부채꼴 3노드 요소

사용자가 제시한 자연좌표 `rho in [0, 1]`, `eta in [0, 1]` 기반 shape function도 구현했습니다.

```text
N1 = 1 - rho
N2 = rho * (1 - eta)
N3 = rho * eta
```

관련 구현은 `src/plate_element/sector.py`에 있습니다. 세 노드 `center`, `arc_start`, `arc_end`에서 `SectorGeometry.from_nodes(...)`로 원호 부채꼴을 만들 수 있습니다.

주의할 점이 있습니다. 이 shape function은 보간 함수로는 nodal value와 partition of unity 조건을 만족하지만, Cartesian 변위 자유도를 갖는 plane stress 요소로 그대로 쓰면 일반적인 등매개 3노드 삼각형과 다릅니다. 원호 경계를 polar mapping으로 표현하기 때문에 중심에서 Jacobian이 퇴화하고, 강체 회전 같은 선형 Cartesian 변위장을 정확히 재현하지 못할 수 있습니다. 그래서 현재는 `experimental` 성격의 부채꼴 요소 유틸리티로 두었습니다.

## 4노드 annular sector 요소

중심 특이점을 피하기 위해 내반경이 있는 4노드 annular sector 요소도 구현했습니다.

노드 순서는 다음과 같습니다.

```text
N1: inner radius, theta_start
N2: outer radius, theta_start
N3: outer radius, theta_end
N4: inner radius, theta_end
```

shape function은 normalized coordinate `rho in [0, 1]`, `eta in [0, 1]`에서 다음 bilinear 형태입니다.

```text
N1 = (1 - rho)(1 - eta)
N2 = rho(1 - eta)
N3 = rho eta
N4 = (1 - rho)eta
```

기하 매핑은 원호를 정확히 보존하도록 polar mapping을 사용합니다.

```text
r = Ri + rho(Ro - Ri)
theta = theta_start + eta(theta_end - theta_start)
x = cx + r cos(theta)
y = cy + r sin(theta)
```

관련 함수는 `AnnularSectorGeometry`, `annular_sector_mesh`, `annular_sector_stiffness`입니다. `annular_sector_mesh(...)`로 만든 mesh는 `assemble_stiffness(...)`와 `element_results(...)`에서 자동으로 annular sector 요소로 처리됩니다.

## 8노드 annular sector solid 요소

4노드 annular sector를 축 방향으로 extrude한 8노드 3D solid 요소도 구현했습니다.

노드 순서는 다음과 같습니다.

```text
bottom face:
N1: inner radius, theta_start, z_bottom
N2: outer radius, theta_start, z_bottom
N3: outer radius, theta_end,   z_bottom
N4: inner radius, theta_end,   z_bottom

top face:
N5: inner radius, theta_start, z_top
N6: outer radius, theta_start, z_top
N7: outer radius, theta_end,   z_top
N8: inner radius, theta_end,   z_top
```

자연좌표는 `rho`, `eta`, `zeta`이고 shape function은 trilinear brick 형태입니다. 기하 매핑은 다음 cylindrical mapping을 사용합니다.

```text
r = Ri + rho(Ro - Ri)
theta = theta_start + eta(theta_end - theta_start)
z = z_bottom + zeta(z_top - z_bottom)

x = cx + r cos(theta)
y = cy + r sin(theta)
```

관련 함수는 `SolidMaterial`, `AnnularSectorSolidGeometry`, `annular_sector_solid_mesh`, `annular_sector_solid_stiffness`입니다. solid mesh는 노드당 자유도 3개 `ux, uy, uz`를 사용하며, 같은 `assemble_stiffness(...)`와 `solve_dirichlet(...)` 경로로 해석됩니다.

## Q4/H8 비교

표준 직선 요소와의 비교도 포함했습니다.

- `q4_annular_sector_mesh(...)`: 같은 polar grid를 표준 straight-edge Q4 요소로 해석
- `h8_annular_sector_solid_mesh(...)`: 같은 cylindrical grid를 표준 H8 요소로 해석
- `h20_annular_sector_solid_mesh(...)`: 같은 cylindrical grid를 20-node quadratic H20 요소로 해석

비교 예제는 같은 노드와 같은 경계조건에서 곡선 요소와 표준 Q4/H8의 기하 오차, 반력, 최대 von Mises 응력을 출력합니다.

`compare_lame_pressure_solid.py`는 내압을 받는 quarter thick cylinder를 plane strain 조건으로 해석하고 Lamé 해석해와 radial displacement error를 비교합니다. 이 예제에서는 curved solid 요소가 원통면 pressure traction을 정확한 원호/원통면에서 적분하고, H8은 chordal straight face에서 적분합니다.

`convergence_lame_dof.py`는 같은 benchmark를 total displacement DOF 기준으로 정리해 `output/lame_dof_convergence.csv`와 `output/lame_dof_convergence.png`를 생성합니다.

`convergence_lame_stress.py`는 요소 중심 Cartesian stress를 cylindrical stress로 변환한 뒤 Lamé 해석해의 `sigma_R`, `sigma_theta`, `sigma_z`, von Mises stress와 비교해 `output/lame_stress_convergence.csv`와 `output/lame_stress_convergence.png`를 생성합니다.

`summarize_lame_results.py`는 displacement/stress convergence CSV를 합쳐 논문용 요약 표 `output/lame_summary_table.csv`, `output/lame_summary_table.md`, `output/lame_summary_table.tex`를 생성합니다.
