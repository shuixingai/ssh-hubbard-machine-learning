# qmeq_ssh 代码审查结论（只汇报问题，未作任何修改）

**日期**: 2026-09-17
**审查对象**: `C:\Users\32493\Desktop\data_creation\qmeq_ssh\` 全部 8 个 py + README.md
**裁决依据**: 本地安装的 qmeq 1.1 源码（`C:\Users\32493\miniconda3\envs\qmeq-env\lib\site-packages\qmeq`）+ QmeQ 1.0 官方论文（arXiv:1706.10104）
**状态**: 本文件只列问题与证据，不含任何代码改动。修改权在用户。

---

## 0. 一句话结论

**可以认为"跑出来会不对"，而且不是一处不对**：有 3 个 bug 各自独立地足以让结果无效（一个让 sweeps 把算好的点全标成 failed，一个让 Coulomb 的 A/B/C 裁决在 QMEQ 路径上根本无法进行，一个让 G4 的第 4 项检查必然 FAIL）。另有 1 个结构性错误（自旋对称下的 `nleads`）是 README 里两条"qmeq bug"的真因，**不是库的 bug**。

README 第 70-85 行那段"qmeq 1.1 有两个 bug / 代码结构完整正确 / 环境需要修"的自我判定，**结论方向是错的**：G4/G5/sweep 跑不动的原因在代码里，不在环境里。

---

## 1. 决定性问题：节点（索引）约定

这是修改任何东西之前必须先定死的一件事，因为它决定了后面所有键的写法。

### 1.1 qmeq 的 `symmetry='spin'` 强制要求"自旋分块"布局

三条独立证据：

| 来源 | 内容 |
|---|---|
| `qmeq/indexing.py:480` | `self.nsingle_sym = nsingle//2 if symmetry == 'spin' else nsingle` |
| `qmeq/leadstun.py:287-294` | `make_tleads_dict` 把每个 `(lead, state)` 复制到 `(lead+nleads_sym, state+nsingle_sym)` |
| `qmeq/leadstun.py:184-185`（`rotate_Tba` docstring） | "Lead labels from 0 to nleads//2 correspond to spin up and nleads//2+1 to nleads-1 correspond to spin down" |

官方论文的手工自旋示例把这件事写得更直白（arXiv:1706.10104，`indexing='ssq'` 段）：

```python
hsingle0 = (5x5 spin-up block)
hsingle  = np.kron(np.eye(2), hsingle0)     # 10x10，前 5 = 块A，后 5 = 块B
tleads = {(0,0): +tl, (0,1): +tl, (1,4): -tr,
          (2,5): +tl, (2,6): +tl, (3,9): -tr}
nleads = 4
```

`np.kron(eye(2), hsingle0)` 把"前一半 / 后一半"钉死了：**单粒子态 `0..L-1` = 块 A，`L..2L-1` = 块 B**。lead 标签也是两两成块的：leads `0,1` 只碰 `0..4`，leads `2,3` 只碰 `5..9`。

### 1.2 代码用的是"交错"布局

`ssh_hubbard.py:11`（以及 `:109-118` 的 `s_index`/`site_from_s`）：

```
s(i, sigma) = 2*i + sigma
```

`ssh_hubbard.py:48-49` 只在**矩阵存储**上做了分块（`h[0:L,0:L]` / `h[L:2L,L:2L]`），但**索引语义**仍是交错的。矩阵分块不等于索引分块——`hsingle_dict[(i,j)]` 里的 `i,j` 一旦跨过半边界，含义就与 qmeq 的假设不一致。

### 1.3 后果

`symmetry='spin'`（brief 指定的强制性能杠杆，用来避开 `4^L` 的墙）与交错节点**不相容**。二选一：

- **(a)** 保留交错节点，放弃 `symmetry='spin'`，丢掉指数墙的唯一解药；
- **(b)** 改成自旋分块，`coulomb` 的键全部重写成 `(i, j+L, j+L, i)` 这一族，`tleads` 的 state 索引也要跟着改。

**这一步没定，其它修改都是空转。**

---

## 2. 三个各自独立致命的 bug

### 2.1 `sweep.py:231` —— 每个成功的点都会被标成 failed 并永久跳过

```python
if Vg_range == 'max':                      # line 181
    ...
    G_max = np.nanmax(res['G']) ...        # line 186  G_max 只在这里被赋值
...
print(f"  -> done (G_max={G_max:.2e}) ...") # line 231  正常路径下 G_max 未定义
```

line 231 这行 print **在 `try` 块内**（`try` 起于 line 180，`except` 在 line 233）。正常路径（stage 1/2/3）下 `G_max` 从未赋值 -> `NameError` -> 被 line 233 的 `except Exception` 吞掉 -> line 235 把该点写进 `failed`。

配合 line 165-168：

```python
if phash in failed:
    print(f"... SKIP (previously failed)")
    continue
```

**结果**：stage 2（1029 点）会"跑完"、每个点都真的算了 QMEQ 解、然后把每个点标成 failed 并写进 checkpoint，重跑时全部跳过。日志上看起来像"全部失败"，实际是算完了全丢。这是最贵的一个 bug。

### 2.2 `qmeq_point.py:68-75` —— `coulomb_variant` 参数在 QMEQ 路径上完全失效

```python
coulomb_mat = build_coulomb(L, U, variant=coulomb_variant)   # line 54，variant 传进去了
...
for i in range(L):
    m_up = 2*i; m_dn = 2*i+1
    if coulomb_mat[m_up, m_dn, m_dn, m_up] != 0:             # line 73  只探测变体 A 的矩阵元
        coulomb_dict[(m_up, m_dn, m_dn, m_up)] = float(U)     # line 74  硬编码变体 A 的键
        coulomb_dict[(m_dn, m_up, m_up, m_dn)] = float(U)     # line 75  硬编码变体 A 的键
```

line 73 的探测条件和 line 74-75 写入的键**都只对应变体 A**。于是：

| 传入 variant | `coulomb_mat[m_up,m_dn,m_dn,m_up]` | 结果 |
|---|---|---|
| `'A'` | `U` (!= 0) | 填充两个键 |
| `'B'` | `0` | **`if` 为假 -> `coulomb_dict` 全空 -> U 静默消失** |
| `'C'` | `0` | **同上，U 静默消失** |

而且 `selftest.py` 的 ED 路径**根本不调用 `build_coulomb`**：`build_fock_hamiltonian_optimized` line 50-60 直接在 diag 上加 `U`（`if occ_up and occ_dn: E_diag += U`），是"按定义"写死的 `U n_up n_dn`。

**结果**：G3 要求"3 个变体中恰好 1 个匹配解析值"——这个裁决**在任何一条路径上都不可能发生**：
- QMEQ 路径：B/C 退化成 U=0，而 U=0 的 dimer 不可能匹配 `(U - sqrt(U^2+16t^2))/2`；
- ED 路径：完全不看 variant，三个变体给出同一个数（要么全 PASS 要么全 FAIL）。

`gen_report.py` 第 5 节那张 A/B/C 裁决表（line 98-107）因此是**填不出来的**。

### 2.3 `gate_g4.py:50` —— 第 4 项检查必然抛 TypeError，被吞成 FAIL

```python
params = dict(L=L, t1=t1, t2=t2, U=U, Vg=Vg, kerntype='Pauli')   # line 15  含 Vg
...
sweep_res = solve_Vg_sweep(**params, Vg_array=Vg_arr)            # line 50
```

`solve_Vg_sweep` 的签名是 `(L, t1, t2, U, Vg_array, kerntype, coulomb_variant, delta, **kw)` —— **没有 `Vg` 这个形参**。于是 `Vg=0.0` 落进 `**kw`，一路传到 `solve_point`（进 `**kw`），再传到：

```python
build_qmeq_system(L, t1, t2, U, Vg, Vbias, kerntype, coulomb_variant, **kw)   # qmeq_point.py:147-149
```

`build_qmeq_system` 的第 5 个形参就叫 `Vg` -> **`TypeError: got multiple values for argument 'Vg'`** -> 被 line 75-77 的 `except Exception as e: print(f"   ERROR: {e}")` 吞掉 -> `cb_pass = False`。

**结果**：G4 的"Coulomb blockade 峰结构"这一项**从来不是物理判断失败，是调用方式失败**，而且日志里只会出现一行 `ERROR:`。

---

## 3. brief 第 4 节四条约束的源码定案（含代码违反情况）

| 条目 | 源码定案 | 代码现状 |
|---|---|---|
| **4.2** Coulomb 索引与 1/2 | qmeq **内部没有 1/2 因子**（`qdot.construct_ham_coulomb` 逐项 `+=`，无系数）。作者自己的测试 `tests/test_builder.py:307-336` 给了规则：**填满两个对称象限时除 2，只填 `m<=n` 一个象限时不除**。`m_less_n` 对字典输入**不做检查不警告**（默认 `True`） | `build_coulomb` 每个 site 填**两个**键（line 81+83 / 86+87 / 90+91）且**都写 `U` 不除 2**——按测试文件的规则这属于"填两份却不除 2"。待数值确认（见第 6 节） |
| **4.3** `tleads` 形状与 lead 约定 | `tleads[(lead, state)] = 幅值`，形状 `nleads x nsingle`。1.1 **没有 `qmeq.Lead` 类**，API 是 `LeadsTunneling`。`mulst`/`tlst` 长度 = `nleads_sym`（不是 `nleads`），`dlst` 为 `(nleads_sym, 2)`。**物理 m 条 lead 必须写成 `nleads = 2m`** | `nleads=2` 却给两个自旋都填了 tleads（line 82-86）——见第 4 节 |
| **4.4** `kerntype` 合法串 | `{'Pauli','Lindblad','Redfield','1vN','2vN','pyPauli','pyLindblad','pyRedfield','py1vN','py2vN','pyRTD','RTD'}`，**大小写敏感**；非法值只 print WARNING 然后**静默回退到 `'Pauli'`** | 用的 `'Pauli'` 合法。但要注意静默回退意味着写错不会报错 |
| **4.5** `indexing` / `symmetry` | `indexing ∈ {'Lin','charge','sz','ssq'}`；`symmetry` 只有 `'spin'` 一个有意义值；`indexing=None` + `symmetry='spin'` + 非 2vN/RTD 时自动设为 `'ssq'`，但**显式给 `indexing='Lin'` 配 `symmetry='spin'` 时不会纠正**；2vN/RTD 不支持自旋对称 | `qmeq_point.py:5` 注释里写的 `indexing='LinLin'` **是非法串**（会静默回退到 `'charge'`，不报错）。`qmeq_point.py:108` 实际传的是 `'Lin'`（合法）。`qmeq_point.py:107` 默认传 `symmetry=None` |

---

## 4. README 里两条"qmeq bug"的真因

README line 70-85 把两件事归给 qmeq，实际上**两件都能在代码里定位到**：

### 4.1 `symmetry='spin'` -> IndexError

**真因**：`qmeq_point.py:97-110` 传 `nleads=2`，同时 `tleads_dict` 里给左 lead（0）塞了两个自旋（state 0 和 1）、给右 lead（1）塞了两个自旋（state `2L-2`、`2L-1`）。

在 `symmetry='spin'` 下 `nleads_sym = nleads//2 = 1`，lead 标签 `0` = 块 A、`>=1` = 块 B。于是 `make_tleads_dict`（`leadstun.py:287-294`）会把 `(1, 2L-2)` 扩成 `(2, 3L-2)`，而 `nleads_sym=1` 只允许 lead 标签 `0` —— 数组填充越界 -> IndexError。

**正确用法**：`nleads = 4`（左/右 x 上/下 = 4 条自旋通道），且 `tleads` **只给块 A 的前一半**，让 qmeq 自己复制：

```python
tleads = {(0, 0): Gamma, (1, L-1): Gamma}    # 只给 up 块：左 lead 0 -> site 0, 右 lead 1 -> site L-1
mulst  = [Vbias/2, -Vbias/2]                 # 长度 = nleads_sym = 2
```

注意 `(1, L-1)` 里的 `L-1` 只有在**自旋分块**布局下才是"site L-1 的 up"——这又回到第 1 节的节点问题。

**结论：不是 qmeq 的 bug，是 `nleads` 与 `tleads` 的用法错误。**

### 4.2 `system.solve()` HANGS

**状态：未定案，且当前"证据"不合格。**

- `qmeq_point.py:95-96` 和 `:137-141`、README line 77-80 三处都断言"hang 是 qmeq 1.1 已知 bug"，但**没有任何一处贴出真实命令与原始输出**。这违反 brief 的铁律（每个 gate 的真实命令+输出必须贴出，否则交付无效）。
- 每次 `solve()` 之前先 print 一行 `"  WARNING: system.solve() may hang (known qmeq 1.1 bug)"`（`qmeq_point.py:155`）——这是**诊断噪音不是证据**，而且会污染 G4/G5 的原始输出。
- `qmeq_point.py:151-162` 的 `try/except Exception` **结构上抓不到 hang**：真挂住就不会抛异常，只会卡死。
- 考虑到 4.1 已经能解释 `symmetry='spin'` 的崩溃，以及 `gate_g4.py` 的 TypeError 能解释 G4 的失败，"solve() 挂死"这个判断需要重新做一次最小复现才能成立。

---

## 5. 验证链条的结构性缺陷：G2/G3 验的不是生产路径

即使 G2/G3 打印 PASS，它们**也不覆盖生产代码实际用的东西**。

### 5.1 G2 是自证（tautology）

`selftest.py:159-169` 手工搭了一个 `h_ssh`，然后和 `diagonalize_hsingle(...)` 比。但 `h_ssh` 的构造循环（line 160-165）和 `build_hsingle` 的构造循环（`ssh_hubbard.py:34-45`）是**逐字相同的同一套写法**。这等于"把矩阵抄了一遍再和自己比"，不是独立验证。真正的独立验证应当来自解析 SSH 能谱或另一套独立实现。

### 5.2 G3 验证的索引序与生产路径不同

- `run_g3_gate` 走 `orbital_ordering='site-first'`（`selftest.py:216`），即**自旋分块**节点；
- 生产路径 `qmeq_point.py` 的 `build_qmeq_system` 走 `build_hsingle`（`ssh_hubbard.py`），即**交错**节点 `2i+sigma`；
- `selftest.py:216` 是**硬编码** `'site-first'`——`ed_ground_state` 的 `orbital_ordering` 形参（line 86-92）在生产路径上从未被用来测交错序。

**结果**：G3 PASS 只能说明"分块序下的 dimer 是对的"，对交错序**一个字都没证**。

### 5.3 brief 2.4（`hsingle` 符号约定）没有真正的检查

`selftest.py:227-229`：

```python
print("\n  Testing hsingle sign convention:")
E0_plus, _, _ = ed_ground_state(2, t1=-1.0, t2=0.0, U=8.0, Vg=0.0)
print(f"  With +t (t1=-1): E0 = {E0_plus:.10f}")
```

**只 print，不与任何基准比较，也不 assert。** 这满足不了 brief 2.4 的要求，`gen_report.py:229` 的 `hsingle_sign_result` 字段没有合法来源可填。

### 5.4 `verify_linear_response` 在全 NaN 时返回 PASS

`qmeq_point.py:268`：

```python
'converged': all(r < 0.01 for r in rel_changes if not np.isnan(r))
```

当所有 `G` 都是 NaN 时，`rel_changes` 全 NaN -> 生成器为空 -> **`all([]) == True` -> 返回 PASS**。即"全部求解失败"会被判为"线性响应收歛"。line 258 的分支 (`if abs(G_vals[i-1]) > 1e-12`) 只保护了除零，没有保护 NaN 输入。

---

## 6. 逐文件问题清单（补充项）

### `ssh_hubbard.py`
1. line 59-61 的 docstring 声称 `variant A: coulomb[m_up, m_dn, m_dn, m_up] = U (gives n_up n_dn)`——但同一份代码在 line 83 又填了 `(m_dn, m_up, m_up, m_dn)`。docstring 只描述了一个键，与实际写入两个键不符。
2. line 82 的注释 `# Symmetric counterpart for Hermiticity` 是**错误的物理理由**：`herm_c` 默认 `False`，qmeq 不会自动补转置；而且这两个键不是彼此的厄米共轭（那该是 `(m_up,m_dn,m_dn,m_up)` vs `(m_up,m_dn,m_dn,m_up)` 交换后的 `(m_up, m_dn, m_dn, m_up)` 形式），这两个键是两个**独立的**算符矩阵元。填两个键的真实效果是数值加倍，与"厄米性"无关。
3. `variant` 三个分支的注释（line 80/85/89）都把四个指标解释成 `<bra| V |ket>` 形式，但 qmeq 的约定是 `(m,n,k,l)` 对应 `a^dag_m a^dag_n a_l a_k`。注释与实际算符对应关系需要重写。
4. line 105 `eigvals, eigvecs = np.linalg.eigh(h[:L, :L])` 只对角化 up 块——因为两个块相同，这是对的，但 line 100-101 的 docstring 说"Returns eigenvalues of the SPINLESS block"，与 line 103 先构造 2Lx2L 再切片的做法有冗余（构造了没用的一半）。

### `selftest.py`
5. line 128-135 与 line 182-189：`hubbard_dimer_analytical` **定义了两次**，函数体完全相同。后定义覆盖前定义，无功能影响，但是明显的复制粘贴残留。
6. line 244 `print(f"  G3: FAIL (only 3/5 U values match)")`——**"3/5" 是硬编码字符串**，与实际匹配个数无关。这属于 brief 明令禁止的"补数"。
7. line 106-107 的 debug 分支用 `0x55555555` / `0xAAAAAAAA` 掩码统计 `n_up`/`n_dn`，这个掩码假设**交错**序（偶数位=up）；但该 debug 分支只出现在 `site-first` 路径上，掩码与节点不一致。
8. line 111 `n_coul = sum(1 for c in range(4**L) ...)` 用了 `4**L` 而非 `dim`，且同样只在 `L==2` 的 debug 里——但 line 111 在 line 117 的 `if L == 2` **之外**，对大的 L 会白算一遍指数级循环。（当前只在 debug=True 且 L 小时触发，风险有限。）
9. `build_fock_hamiltonian_optimized` 的 JW 符号（line 74-80）**是正确的**：`parity` 取自 `lo+1..hi-1` 之间的占据数，与 `c^dag_i c_j` 的标准符号一致。这一项没问题。

### `qmeq_point.py`
10. line 90 `tlst = [T, T]` 是**死变量**（line 104 又写了一遍）。
11. line 182-192：`Vbias==0` 时为了一个线性电导，**再构造并求解两次完整系统**（`+delta` 和 `-delta`）。叠加 line 147 的第一次求解，**每个 Vg 点 = 3 次完整 QMEQ 求解**。stage 2 是 1029 点 -> 3087 次求解。这是性能上的 3 倍浪费，应共享 `build_qmeq_system` 或直接复用 `system`。
12. line 166 注释 "array of currents per lead"，line 194 `G = abs((I_p[0]-I_m[0])/(2*delta_val))` 取 `abs`——线性电导取模是对的，但**符号信息被丢弃**，若后续要看电导的奇偶性（例如判断空穴/电子输运）就拿不到了。
13. line 168-176 的 `N` 计算：`for idx, ind in enumerate(si.chargelst[charge]): N += charge * phi0[ind]`。在 `indexing='Lin'` 下，态标签的 `charge` 是否**只计中心区**（不含 lead 占据）需要核实——若含 lead，N 会被 lead 电子污染。**待校验**。brief 要的是中心区粒子数，`indexing='charge'` 是更自然的选择。
14. line 92 `dband = 1000.0 * T`，T=0.01 -> `dband = 10.0`。带宽只有 10（能量单位 t1=1），远小于 SSH 带宽 `~4(t1+t2)`；是否足够"宽"需要与 T 一起核对。xigen **待校验**。
15. line 64-66 为所有对角元补 0.0——`hsingle_dict` 里补零对角无实际作用（缺省即 0），但会**掩盖**"对角元被正确写入"这件事，无害。

### `sweep.py`
16. line 192-193 `'I': [0.0], 'N': [0.0]`——stage 4 分支把电流和粒子数**硬写成 0**。这是 brief 明令禁止的"补数"（`不许补数，标待校验`）。stage 4 的 `.npz` 里 `I`/`N` 两列全是假的。
17. line 195 `'success': [True]` 无条件为真，即使 line 186 的 `G_max` 是 `nan`（`np.any(res['success'])` 为假时）。"成功但 G=nan"会被当成有效点进入图 2。
18. line 145-152 的 checkpoint 恢复路径 `results['Vg'].append(res['Vg'])`（**append 一个 list**），而 line 213 的正常路径是 `results['Vg'].extend(...)`（展开）。两条路径混用后 `results['Vg']` 变成"list 和 float 混杂"，line 244 `np.array(results['Vg'])` 会退化成 object 数组或报错，`plot.py` 的切片 `Vg[idx:idx+n_vg]` 随之失效。**resume 出来的 npz 是坏的。**
19. line 82-83 `param_hash` 不含 `Vg_range`、不含 `stage`。stage 2 与 stage 4 的 `t2_t1` 完全一样（都是 `linspace(0.5,1.5,21)`）、`L` 都是 4、有重叠的 `U` 值 -> **hash 会撞**。目前靠 `out_file` 不同来隔离（`stage2.npz` / `stage4.npz`），但 hash 本身不具备自描述性，一旦换 out 文件命名就会串。
20. line 187 `Vg_max = Vg_fine[np.nanargmax(res['G'])]`——若 `res['G']` 全 NaN，`np.nanargmax` 抛 `ValueError` -> 被 line 233 吞掉 -> 又会踩到 2.1 那个"算完标 failed"的坑。
21. line 225 `if completed_count % 10 == 0`——`completed_count` 的初值是**已恢复的点数**（line 155），所以 resume 之后 checkpoint 的保存节奏会整体偏移，不是每 10 个新点一次。

### `plot.py`
22. line 117 `ax.set_yscale('log')`——`G` 可能为 0 或负（尤其 `abs()` 之前的值、或 NaN），log 轴下这些点**静默消失**，图上看起来像"缺数据"而不是"数据为 0"。
23. line 201 `for i, r in enumerate(results[:6])`——`N(Vg)` 图**只画前 6 个参数组**，是任意截断，没有说明也没有可配置开关。
24. line 223-224 的半满参考线注释写的是 `"L=4, 2L=8 sites -> half = 4"`——**数值对、推理错**。半满对 L 个格点的 Hubbard 链是 N=L（每格点 1 个电子），不是"2L=8 个 site 的一半"（`2L` 是自旋轨道数不是格点数）。`y=6` 同理。
25. line 49 `if Vg_range == 'max'`：`Vg_range` 从 npz 里读出来可能是 numpy 数组，与该字符串比较会返回数组 -> `if` 抛 `ValueError: truth value of an array is ambiguous`。当前因为存的是 list 而侥幸能跑。
26. line 114 `group[0]["params"]["L"]`：`group` 在 line 89 定义于同一循环体内，当前不会未定义；但 line 89 对每个 `r` 都**重新过滤一遍全部 results**（O(n^2)），且 `group` 与 `r` 信息重复，属于冗余。

### `gen_report.py`
27. **line 128 会让 `generate_report` 永远崩溃**：模板里写着 `2D map $G_{max}(t_2/t_1, U/t_1)$`，而 line 260 用的是 `REPORT_TEMPLATE.format(**context)`——`{max}` 被当成替换字段 -> **`KeyError: 'max'`**（`defaults` 里没有 `max` 键）。line 184 有同样的问题（在 `plot.py` 里，不参与 format，安全）。**`gen_report.py` 目前无法产出任何报告。**
28. line 211-212 与 line 227-228：`defaults` 里 `'coulomb_variant'` 和 `'variant_reason'` **各出现两次**，后一组静默覆盖前一组。无功能影响，但是复制粘贴残留。
29. line 176-181 `count_lines` 里的 `except:` 是**裸 except**，会吞掉 `KeyboardInterrupt`/`SystemExit`；且失败时返回 0，报告里会静默显示 "0 行"。
30. 第 5 节裁决表（line 100-107）只有 A/B/C 三行——没有"只填一个键"的规范变体（见第 6 节末），因此即使表填满了也无法裁决 2.2 里的核心问题。
31. line 143-144 / 154-156：`dev1`/`pend1` 只预留了 1 行，但模板正文写的是 `| 1 | ... |` 之后接 `| 2 | ... |`。多于一处的偏差/待校验项无处安放。

### `README.md`
32. line 26 `python selftest.py  # THESE WORK`——但如 5.1-5.3 所述，G2 是自证、G3 验的是另一套索引序、2.4 无检查。"THESE WORK" 是过度声明。
33. line 30 `python qmeq_point.py --L 2 --t1 1.0 ...`——`qmeq_point.py` 的 `main()`（line 272-295）**没有 argparse，不接收任何命令行参数**。这条命令会忽略全部参数、跑死参数 L=4/t2=0.893/U=2。**README 的 Quick Start 第 4 步是错的。**
34. line 70-85 的 CRITICAL 段（已见第 4 节）方向性错误。
35. line 102-103 有两个条目都编号为 `3`（"Or try Linux/WSL" 和 "Once environment fixed"）。
36. line 50-52 的 stage 点数：stage 2 写 1029 = 21 x 49 ✓；stage 3 写 "~147" = 3 x 49 ✓；stage 4 写 231 = 21 x 11 ✓。**这三个数是对的。**
37. line 56-58 "Resume with `--resume` (default)"——`sweep.py` 的 argparse 只有 `--no-resume`（line 265），没有 `--resume`。文档描述的开关不存在。

---

## 7. 待校验 / 未定案（不许补数，此处不猜）

以下 5 项目前**没有证据**，必须做实验或读源码才能填，任何情况下不许按"应该是"填数：

1. **变体 A 填两个键是否等于 2U。** 这是 4.2 剩下的唯一未决问题。源码能给出规则（填两份要除 2），但不能给出"偏离规则后差多少"。
   - 最小验证：L=2 dimer，对比
     - 规范单键 `{(0,1,1,0): U, (2,3,3,2): U}`（或按 `m_less_n=True` 的形式）
     - 代码的变体 A（两个键都写 `U`）
     - `variant B` / `B+转置` / `C`
     对解析值 `(U - sqrt(U^2+16t^2))/2`（`selftest.py:135` 的公式）。
   - **此实验此前已被用户拒绝执行一次，未获授权前不跑。**
2. **`symmetry='spin'` 下 `coulomb` 字典的精确写法**：键的索引范围是"仅自旋分块的前一半"还是"全范围但只填特定自旋组合"。两条线索需要对齐：
   - `tests/test_builder.py` 里 `symmetry='spin'` 用的是 **spinless 尺寸**（`range(4)`）的 dict；
   - `qdot.make_coulomb_dict` 内部生成的混合自旋键 `(m, n+ns, k+ns, l)` / `(m+ns, n, k, l+ns)`。
   - 定案方式：逐字读 `qmeq/qdot.py` 的 `make_coulomb_dict` 全文 + 必要时跑一次 `symmetry='spin'` 的最小 builder。
3. **`system.solve()` 是否真的会挂死**（README 断言，无原始输出）。需要一次最小复现 + 真实命令与原始输出。
4. **`indexing='Lin'` 下 `N` 的计算是否含 lead 电子**（`qmeq_point.py:168-176`）。需要核实 `si.chargelst` 的语义。
5. **`dband = 10.0` 是否足够宽**（`qmeq_point.py:92`）。需要与 T、SSH 带宽一起核对。

---

## 8. 修改顺序建议（仅建议，未执行）

若决定修，依赖顺序是：

```
第 1 步  定节点（自旋分块 vs 交错，以及是否要 symmetry='spin'）
          -> 决定 coulomb 的键族和 tleads 的 state 索引，其它一切依赖它
第 2 步  修 nleads（4）与 tleads（只给 up 块）—— 4.1 的 IndexError 随之消失
第 3 步  修 coulomb_dict 的构造（2.2，取消硬编码变体 A）
第 4 步  修 sweep.py:231 的 G_max（2.1）与 stage 4 的补数（清单 16/17）
第 5 步  修 gate_g4.py:50 的 Vg 冲突（2.3）
第 6 步  修 gen_report.py 的 {max} KeyError（清单 27）
第 7 步  重建验证链条：G2 换独立实现、G3 改测生产索引序、2.4 加真断言
第 8 步  再跑最小复现，关闭第 7 节那 5 个待校验项
```

第 1 步与第 7 步是**不能跳的**：前者决定所有键的写法，后者决定"跑对了"这个判断本身是否可信。

---

## 9. 审查方法与覆盖面

- 本文件依据：qmeq 1.1 本地源码（`indexing.py` / `leadstun.py` / `qdot.py` / `builder/validation.py` / `tests/test_builder.py`）+ QmeQ 1.0 官方论文（arXiv:1706.10104）。
- **未执行任何代码**：没有跑任何 `.py`，没有构造 Builder，没有调用 `solve()`。全部结论来自源码阅读与静态分析。
- **未修改任何文件**：本次审查新增的唯一文件是本文件。
- 网络：`github.com` 的抓取被环境策略拦截（`Unable to verify if domain github.com is safe to fetch`），因此 `github.com/gedaskir/qmeq-examples` **未能核对**。该仓库若要用于交叉验证，值得看的两个点恰好是本文的两个关键结论：(a) 任何 `symmetry='spin'` 的例子里 `nleads` 是几、`tleads` 给了几条；(b) 对应 `coulomb` 字典的键长什么样。第 7 节第 2 项也可以由它一并关闭。

*End of findings.*
