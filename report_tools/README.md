# `data_creation/report_tools/` —— 出图 / PPT 工具

> **状态（2026-10-08）**：从仓库根移入本目录。这些脚本**只消费已在仓库根的数据、只往仓库根出图**，
> 不产生新物理结论，因此不参与主线判据。

## 路径约定（移动时改过）

所有脚本内部的 `HERE` / `_HERE` 已重新定义为 **仓库根**
（`dirname(dirname(abspath(__file__)))`），因此：

* `sys.path.insert(0, HERE)` 仍能找到 `baseline_ml.py` / `kernel_ml_utils.py`；
* `os.chdir(HERE)` 后那些**按 cwd 写的相对 `np.load("qiskit_simulation/...")`** 仍然正确；
* 输出仍然落在**仓库根**的 `report_final/` 与 `report_classical5/`（脚本自身不会写出子目录）。

⚠️ 若把脚本再移动一层，**必须同步改这个基准**，否则出图会静默落到错误目录。

## 文件清单

| 文件 | 作用 | 输出 | 依赖 |
|---|---|---|---|
| [`report_classical5.py`](report_classical5.py) | 栏① 经典端汇报图（4 张）+ 一页 markdown | `report_classical5/` | numpy + matplotlib + sklearn |
| [`report_fig3_8feat.py`](report_fig3_8feat.py) | fig3 的 **8 特征变体**（协议与 classical5 的 fig3 完全一致，便于对比；不覆盖原图） | `report_classical5/fig3_diagnostics_8feat.png` | 同上 |
| [`report_qkm.py`](report_qkm.py) | 三栏对决汇总图（栏②量子核 + 栏③DQAP 烟测 + 三栏同点表） | `report_final/` | numpy + matplotlib + sklearn |
| [`make_assets.py`](make_assets.py) | PPT 公式与示意图素材 | `report_final/assets/` | matplotlib（需 LaTeX 渲染公式） |
| [`make_deck.py`](make_deck.py) | 组装进展汇报 PPT | 桌面 | python-pptx + Pillow |
| [`export_render.ps1`](export_render.ps1) | 渲染导出辅助 | — | — |

## 运行

```powershell
python data_creation/report_tools/report_classical5.py     # 从任何 cwd 均可
python data_creation/report_tools/report_qkm.py
python data_creation/report_tools/report_fig3_8feat.py
python data_creation/report_tools/make_assets.py
python data_creation/report_tools/make_deck.py
```

⚠️ `report_qkm.py` 会读 `qiskit_simulation/qkm_featuremap_weak5.npz`（19 MB）。
该文件**已被 `.gitignore` 忽略**（保留在磁盘、不入 git）——如果它被删了，本脚本会报文件不存在。
