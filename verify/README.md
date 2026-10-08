# `data_creation/verify/` —— 可复现验证脚本（**支撑已定结论**）

> **状态（2026-10-08）**：本目录收集**"使命已定、结论仍被引用"**的验证脚本。
> 与 `archive/` 的区别：`archive/` 是**探索性**的一次性工作（结论已并入文档后基本不再需要跑）；
> `verify/` 是**引用时可能还要重跑一遍**的对照实验。
>
> 主文档入口：[`../主线修正备忘_相分类信息含量审计_20260928.md`](../主线修正备忘_相分类信息含量审计_20260928.md)

## 路径约定（2026-10-08 重整时改过，**注意**）

脚本已从仓库根移入本目录。所有脚本内部的"基准目录"已从
`dirname(abspath(__file__))` 改为 **仓库根** `dirname(dirname(abspath(__file__)))`，
因此 `join(BASE, "*.npz")`、`sys.path.insert(0, BASE)`、`--data-dir` 默认值**行为与移动前一致**。
**从任何 cwd 都可直接运行**，不要 `cd` 进本目录后依赖相对路径。

## 文件清单

| 脚本 | 验证什么 | 依赖 | 状态 / 注意 |
|---|---|---|---|
| [`ph_symmetry_check.py`](ph_symmetry_check.py) | ★ **半满 SSH-Hubbard 的电子-空穴对称性**：严格恒等式 `PHP† = H + U(N_site−N)`、半满扇区上精确成立、破坏性预注册对照、谱反射、密度约束 | numpy/scipy + qiskit（对撞项目函数） | ✅ **50 条判据、失败 0**。这是 v23 更正"手征对称保护"表述的依据 |
| [`berry_tbc_contrast_check.py`](berry_tbc_contrast_check.py) | ★ **TBC 标签机制最小对照**：项目 `sp_zak_phase` vs 重实现的 `mb_berry` 风格定 N 循环 | numpy/scipy + qiskit | ✅ `exit=0`。A 节 12/12；曾用于定位**我自己的 Berry 相位实现 bug** |
| [`audit_phase_label.py`](audit_phase_label.py) | **F1–F11 标签信息含量审计**：标签 U 无损性 / 闭式阈值等价性 / 临界点位置 | numpy | ✅ 主文档 §3.4 的数据源 |
| [`check_mott_vs_topo.py`](check_mott_vs_topo.py) | Mottness 与拓扑的**正交性** + 可分性 CV | numpy | ✅ |
| [`phase_blind_audit.py`](phase_blind_audit.py) | **相位盲审计**：哪些经典特征能看见波函数相位、哪些是相位盲的 | numpy | ✅ |
| [`t2p_structure_check.py`](t2p_structure_check.py) | 次近邻 `t2'` **到底该写成什么**（哪一类真正破手征） | numpy | ✅ 数据源：`floquet/FLOQUET_结论存档_20261006.md` §3.3.7（原主文档 §3.3.7，v24 已搬） |
| [`build_z2_labels.py`](build_z2_labels.py) | **方案 B**：多体 Z₂ 电荷 Berry phase 标签生成器 | qiskit（ED） | ⚠️ **方案已失败**（`Δ≠0` 时 54.2% 未定点）；**保留作错误记录**，勿当标签源 |
| [`qkm_staggered.py`](qkm_staggered.py) | 交错势/交错 U 数据集的 kernel 首测 + **物理自检**（`Δ` 生效 / `μ` 旁观者 / `ΔU` 非旁观者） | numpy + sklearn | ✅ |

## 运行

```powershell
python data_creation/verify/ph_symmetry_check.py
python data_creation/verify/berry_tbc_contrast_check.py
python data_creation/verify/audit_phase_label.py
python data_creation/verify/check_mott_vs_topo.py
python data_creation/verify/phase_blind_audit.py
python data_creation/verify/t2p_structure_check.py
python data_creation/verify/qkm_staggered.py --npz test_smoke.npz
python data_creation/verify/build_z2_labels.py --ref test_smoke.npz --max-pts 8 --n-theta 12
```

## ⚠️ 本目录内的已知缺陷（**不要误当结论**）

1. **`build_z2_labels.py` 对应的方法已失败**。`Δ≠0`/`ΔU≠0` 区域 54.2% 的点给不出定值。
   结论与成因见 `../方案B_Z2标签_实现与验证记录_20260929.md`。
2. **`SSH_Zak_Phase_完整原理.md` §5.3 的 `e^{iπŜ^z}` 投影公式经数值验证不适用**——
   若有人想在 `verify/` 里"补上"它，先读 `../SSH_Zak_Phase_完整原理.md` 与主文档 §8.5。
3. `ph_symmetry_check.py` 里的 `P` 与 `η` 有一个**整体符号自由度**（`P → −P` 与 `η → −η` 等价），
   A 节会打印实际观察到的模式（`-η`）。这不影响任何物理结论（A–B 键上 `η_iη_j` 不变）。
