# Q-04 — “差 ≤1σ、无架构排序”的统计依据

- 优先级：**P1** ｜ 类型：统计 / 措辞 ｜ 状态：`OPEN`
- 一句话：“特征端内部五个学习器差 ≤1σ、无架构排序”这句话依赖一个**没写死的 σ**
  （哪个 std？跨 seed 还是跨 Gtr？ddof=0 还是 1？n=4 时 std 的稳定性？），
  同时“D7 无收益”（equivariant 0.641 / nonlocal 0.609 vs qcnn 0.797 / cnn 0.844）也需要用同一条 σ 判。

## 可核查的声明（作者当前写下的）

1. `README.md:21`：
   > 特征端内部（4096 shots）无架构排序：ridge / CNN / QCNN / RBF / kNN 差 ≤1σ；等变/非局域 QCNN 更低。
2. 总表 §1：“4096 时 classic_cnn 0.724±0.11、qcnn_pooling 0.724±0.08、ridge 0.714±0.09——三者差 ≤0.01，无排序”。
3. 总表 §0b 结论：“两个 D7 网络 …… 全低于 qcnn / cnn”。
4. 总表 §1 的 `seed-std 0.08–0.11` 是**跨 4 seeds 的 std**；但 `_aggregate` 里的 std 是**跨 4 cells 的 population std（ddof=0）**。

## 证据包

| 材料 | 位置 |
|---|---|
| std 的定义（ddof=0） | `kernel_compare.py:375-389`（`np.std(vals, ddof=0)`） |
| which σ 被引用 | 总表 §1 两张表的 `seed-std 均值` 列、README 第 21 行 |
| xrow_hi JSON | `results/qcnn11_formal_g002_jitter03_xrow_hi/qcnn11_compare_3x3_s17_20261228_224322.json` → `cells[*].learners.<lm>.accuracy`（按 shots/Gtr 分组） |
| d7 JSON | `results/qcnn11_formal_g002_jitter03_d7/qcnn11_compare_3x3_s17_20261229_121442.json` → 同字段 + `equivariant_qcnn` / `nonlocal_qcnn` |
| 主表 | `QCNN11_compare_g002_jitter03_交叉对照_总表.md` §1、§0b |

## 判定规则

| 情形 | 判定 | 依据 |
|---|---|---|
| 能明确说出“σ 是哪一条”（定义 + 计算范围），且所有“差 ≤1σ”的句子与它一致 | **PASS** | 写出 σ 的定义与你算出的实际倍数 |
| 不同句子用了不同 σ，或有句子根本找不到 σ 来源 | **FAIL** | 逐句列 |
| n=4 的 std 不足以支撑该措辞（例如某个“差 ≤1σ”实际比值 >1） | **FAIL** | 给实际比值 |
| 材料不足 | **UNSURE** | — |

## 已知事实（本地预查）

- 4096/Gtr8（4 cells）的 mean ± **ddof=0** std：ridge 0.8125±0.0722、cnn 0.8438±0.0807、
  qcnn 0.7969±0.0938、rbf 0.7656±0.1067、knn 0.7656±0.0786。
  → cnn−qcnn = 0.047（约为 qcnn 的 0.5σ）；cnn−rbf = 0.078（约为 rbf 的 0.73σ）；最大差 < 1σ。
- 4096 跨 Gtr（12 cells）的 mean ± std：ridge 0.7135±0.1263、cnn 0.7240±0.1471、qcnn 0.7240±0.1013、
  rbf 0.7604±0.1125、knn 0.7448±0.0978 → 最大差 0.047（rbf−ridge），< 0.4σ。
- D7/Gtr8：equivariant 0.6406±0.0786、nonlocal 0.6094±0.1386；
  qcnn 0.7969 与 nonlocal 的差 0.1875：用 nonlocal 的 σ 判是 **1.35σ**，用 qcnn 的 σ 判是 2.00σ；
  cnn 0.8438 与 equivariant 的差 0.2031 是 2.58σ。→ “D7 更低”在 1.3–2.6σ 之间，取决用谁的 σ。
- `nonlocal` 的标签置换 null 均值高达约 0.578（Gtr8，4 cells），与 acc 0.609 之间只差 0.031
  —— 这对其“有信号”的判断比 σ 更关键。
- 精度提示：cnn−qcnn 差值的精确值是 0.046875（不是 0.047），按 4 位小数写时应为 0.0469。

## 反方观点

> “’差 ≤1σ’是描述性的话，不是检验；σ 取各组种子 std 的均值（0.08–0.11），论点只是‘没有一边倒’。”

## 交付要求

按 `FINDINGS_TEMPLATE.md` 写 `findings_Q-04.md`；§1 必须给出你逐对算的“差值 / σ 比”表。

## Prompt（可直接复制：先贴 `PROMPTS.md` §0 通用契约，再贴这一段）

```text
审核 issue Q-04（“差 ≤1σ、无架构排序”的统计依据）。
请判断：
1. kernel_compare.py 的 _aggregate 里 std 是 ddof=0 还是 1，作用在哪一层（cells/points/Gtr 平均）；
2. 文档里“差 ≤1σ”的那句话，σ 实际是哪一条（逐点 4-seed std？跨 Gtr 的 12-cell std？还是两者的平均？）；
3. 4096/Gtr8 与 4096/跨 Gtr 两层下，五个学习器两两的“差值 / σ 比”分别多大，哪些真的 ≤1σ；
4. D7 的 equivariant / nonlocal 与 qcnn / cnn 的差是几 σ，“D7 更低/无收益”这句是否站得住。

证据：
- kernel_compare.py:375-389
- results/qcnn11_formal_g002_jitter03_xrow_hi/qcnn11_compare_3x3_s17_20261228_224322.json
- results/qcnn11_formal_g002_jitter03_d7/qcnn11_compare_3x3_s17_20261229_121442.json
- QCNN11_compare_g002_jitter03_交叉对照_总表.md §1 与 §0b；README.md:21

限制：只能手算/读文件，不得运行脚本。

输出：findings_Q-04.md（按 FINDINGS_TEMPLATE.md）。
```
