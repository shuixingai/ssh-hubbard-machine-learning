# -*- coding: utf-8 -*-
"""一键核准确率校验：把 qkm_u2_grid.npz 的 K_DQAP 喂进 qkm_ml.py 的三栏协议。

用法（在桌面）：  python3 kernel_acc_check.py
做了什么：
  1. 自动备份旧产物 qkm_ml_M3.npz -> qkm_ml_M3_oldgrid_backup.npz（仅首次）
  2. 调用 qkm_ml.main()：栏① 经典 RBF-SVM/KRR、栏② K_DQAP precomputed-SVM/KRR、
     栏③ 混合核扫描，全部折内选参 + Wilson CI
  3. 新结果写回 qkm_ml_M3.npz（旧值已备份，勿慌）
看哪行：[4] 栏② 的 acc = K_DQAP 的分类正确率（本次校验的目标数字）。
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
QS = os.path.join(HERE, 'data_creation', 'qiskit_simulation')
if not os.path.isdir(QS):
    sys.exit('找不到 ' + QS)
sys.path.insert(0, QS)

old = os.path.join(QS, 'qkm_ml_M3.npz')
bak = os.path.join(QS, 'qkm_ml_M3_oldgrid_backup.npz')
if os.path.exists(old) and not os.path.exists(bak):
    shutil.copy2(old, bak)
    print('[backup] 旧产物已备份 ->', bak)

import qkm_ml
qkm_ml.main(M=3, qkm_path=os.path.join(QS, 'qkm_u2_grid.npz'))
