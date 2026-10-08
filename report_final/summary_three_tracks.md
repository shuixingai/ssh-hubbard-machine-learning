# 三栏对决数字汇总（report_final）

生成：report_qkm.py（只读既有 npz，无重训练）

## 栏① 经典特征 + RBF-SVM（baseline_results_classical5.npz）
- classical5（gap4/ee/dimer/s_occ/lam_half）：**acc = 100%**（95% CI [99.65, 100]，1092/1092），null = 51.4%
- 单特征 ee 独自 100%（ES 熵 ≈ 完整序参量：平庸 ≈0.45 / 拓扑 ≈1.90）；KTA(classical5) = 62.44%

## 栏② 经典特征 → ZZ 特征图 → 量子核 SVM
强特征组（['ee', 'dimer']，U∈{0,3}，312 点）：
- QKM acc = 100.0%（CI [98.8, 100.0]），同特征 RBF = 100.0%，null = 51.1%
- KTA：QKM 32.6% vs RBF 78.7%

弱特征组（['gap4', 'gap3', 'gap2', 's_occ', 'lam_half']，全 7 层 U，1092 点，encoding π/2·tanh(std), depth=1, linear）：
- QKM acc = 89.4%，同特征 RBF = 91.8%，classical5 RBF = 100%
- KTA：QKM 16.6% vs RBF 12.0%

**读法**：同特征下量子核 ≈ 经典核、从不超越；与 Huang–Kueng–Preskill PRL 2021（经典数据 → 量子无指数优势界）与 Bowles–Ahmed–Schuld 2024（QML benchmark 系统性偏倚）一致。Claim 锁死 = “量子核携带同等定相信息 + 可硬件化”，非“量子赢经典”。

## 栏③ DQAP 量子生成特征（qkm_grid_M3.npz 烟测 3 点）
- U=0 → Q=1.000；U=2.67 → Q≈1.000；U=4 → Q=0.172（Hubbard 污染，协议排除）
- 取样协议（2026-08-14 定案）：U=2 主层 + U=0 参照、每层 30 点、同一批 (t1,t2) 坐标；**服务器运行中**
- 一个态多次读出：fidelity 核 / ⟨Z⟩ / ⟨n⟩ / 关联矩阵；协议硬件无关、可迁移真机

## 决策图（qkm_ml_M3.npz 旧口径 312 点）
- QKM 在该子集 acc = 100.0%，相边界贴合 t1=t2 线
