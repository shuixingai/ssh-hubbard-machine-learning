#!/usr/bin/env python3
"""make_deck.py — 组装进展汇报 PPT → 桌面"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 仓库根（脚本已移入 report_tools/）
os.chdir(HERE)
sys.path.insert(0, HERE)

from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
from lxml import etree

R = os.path.join(HERE, "report_final")
A = os.path.join(R, "assets")
RC = os.path.join(HERE, "report_classical5")
QK = os.path.join(HERE, "qiskit_simulation")
DESK = os.path.dirname(HERE)

NAVY = RGBColor(0x1F, 0x38, 0x64)
RED = RGBColor(0xC0, 0x39, 0x2B)
BLUE = RGBColor(0x24, 0x71, 0xA3)
GREEN = RGBColor(0x1E, 0x84, 0x49)
GOLD = RGBColor(0xB7, 0x95, 0x0B)
GRAY = RGBColor(0x66, 0x66, 0x66)
DARK = RGBColor(0x22, 0x22, 0x22)
LIGHT = RGBColor(0xF4, 0xF6, 0xF7)

FONT = "Microsoft YaHei"
EMU_IN = 914400

# fig2 上排裁剪
src = Image.open(os.path.join(RC, "fig2_phase_map.png"))
w, h = src.size
src.crop((0, 0, w, h // 2)).save(os.path.join(A, "fig2_top.png"))

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def _ea(run):
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", FONT)


def tb(slide, x, y, w, h, lines, valign=MSO_ANCHOR.TOP):
    """lines: list of (text, size, bold, color, align, space_after_pt)"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    first = True
    for (text, size, bold, color, align, after) in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.space_after = Pt(after)
        run = p.add_run()
        run.text = text
        f = run.font
        f.size = Pt(size)
        f.bold = bold
        f.color.rgb = color
        f.name = FONT
        _ea(run)
    return box


def bullet_block(slide, x, y, w, h, items, size=15, after=8, gap_lead=0):
    """items: list of (marker_color, [seg, seg...]) seg=(text,bold,color) or plain str"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for color, segs in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(after)
        if color is not None:
            r0 = p.add_run()
            r0.text = "▪ "
            r0.font.size = Pt(size)
            r0.font.color.rgb = color
            r0.font.name = FONT
            _ea(r0)
        elif color is None:
            pass
        if isinstance(segs, str):
            segs = [(segs, False, DARK)]
        for seg in segs:
            text, bold, scolor = seg
            r = p.add_run()
            r.text = text
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = scolor if scolor else DARK
            r.font.name = FONT
            _ea(r)
    return box


def pic_fit(slide, path, x, y, max_w, max_h, center=True):
    im = Image.open(path)
    iw, ih = im.size
    ar = iw / ih
    w = max_w
    h = w / ar
    if h > max_h:
        h = max_h
        w = h * ar
    px = x + (max_w - w) / 2 if center else x
    py = y + (max_h - h) / 2 if center else y
    return slide.shapes.add_picture(path, Inches(px), Inches(py), Inches(w), Inches(h))


def title_bar(slide, text, page=None, sub=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0),
                                 Inches(13.333), Inches(0.16))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tb(slide, 0.55, 0.32, 11.5, 0.7, [(text, 25, True, NAVY, PP_ALIGN.LEFT, 0)])
    if sub:
        tb(slide, 0.58, 0.92, 12.0, 0.4, [(sub, 13.5, False, GRAY, PP_ALIGN.LEFT, 0)])
    if page:
        tb(slide, 12.35, 7.08, 0.85, 0.35,
           [(str(page), 11, False, GRAY, PP_ALIGN.RIGHT, 0)])
        tb(slide, 0.55, 7.08, 6.0, 0.35,
           [("SSH-Hubbard 量子机器学习 · 进展汇报", 9.5, False, GRAY, PP_ALIGN.LEFT, 0)])


def card(slide, x, y, w, h, head, head_color, lines, fill=LIGHT):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                Inches(w), Inches(h))
    sh.adjustments[0] = 0.055
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = head_color
    sh.line.width = Pt(1.4)
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.12)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = head
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = head_color
    r.font.name = FONT
    _ea(r)
    for text, size, bold, color in lines:
        p2 = tf.add_paragraph()
        p2.space_after = Pt(4)
        r2 = p2.add_run()
        r2.text = text
        r2.font.size = Pt(size)
        r2.font.bold = bold
        r2.font.color.rgb = color
        r2.font.name = FONT
        _ea(r2)
    return sh


DARK_S = (DARK,)

# ═════════════════════════ S1 标题 ═════════════════════════
s = prs.slides.add_slide(BLANK)
band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.9),
                          Inches(13.333), Inches(1.6))
band.fill.solid()
band.fill.fore_color.rgb = NAVY
band.line.fill.background()
tb(s, 0.9, 1.5, 11.5, 1.2,
   [("拓扑相识别的量子机器学习", 40, True, NAVY, PP_ALIGN.LEFT, 0)])
tb(s, 0.9, 2.75, 11.8, 0.8,
   [("SSH-Hubbard 模型：经典核 · 量子核 · 量子生成特征 的三栏对决", 21, False, DARK, PP_ALIGN.LEFT, 0)])
tb(s, 0.9, 3.9, 11.0, 1.4,
   [("一个面向非 QML 背景听众的原理型进展汇报", 15, False, GRAY, PP_ALIGN.LEFT, 14),
    ("数据：1183 参数点全标注数据集 ｜ 方法：核方法与量子线路 ｜ 状态：①②完成，③取样中",
     15, False, GRAY, PP_ALIGN.LEFT, 0)])
tb(s, 0.9, 6.25, 11.8, 1.0,
   [("周元熹 ｜ 南方科技大学 物理学系 ｜ 2026 年 8 月", 15, True, RGBColor(0xFF, 0xFF, 0xFF), PP_ALIGN.LEFT, 5),
    ("合作讨论：王远峰（粤港澳大湾区量子科学中心）· 暑期研究项目：秦琦 教授（香港城市大学）",
     11.5, False, RGBColor(0xD5, 0xDD, 0xEA), PP_ALIGN.LEFT, 0)])

# ═════════════════════════ S2 一页速览 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "一页速览", 2)
card(s, 0.55, 1.55, 3.95, 3.3, "① 建了什么", BLUE,
     [("• 1183 点 (t₁,t₂,U) 网格，逐点 Berry phase 标注", 13.5, False, DARK),
      ("• L=8 精确对角化 5 个多体特征", 13.5, False, DARK),
      ("• DMRG（L=20, ITensors）交叉验证", 13.5, False, DARK),
      ("• 三源独立纪律：特征/标签/量子态无泄漏", 13.5, True, DARK)])
card(s, 4.70, 1.55, 3.95, 3.3, "② 比了什么", RED,
     [("同一批数据 × 三种相似度引擎：", 13.5, True, DARK),
      ("• 栏① 经典特征 → RBF 核 → SVM", 13.5, False, DARK),
      ("• 栏② 同特征 → 量子特征图 → 保真度核", 13.5, False, DARK),
      ("• 栏③ DQAP 电路生成量子特征", 13.5, False, DARK),
      ("①② 全网格 1092 点完成（1183−91 临界带）；③ 取样进行中", 13.5, False, GRAY)])
card(s, 8.85, 1.55, 3.95, 3.3, "③ 看到什么", GREEN,
     [("• 栏① classical5：acc = 100%", 13.5, False, DARK),
      ("• 栏② 量子核 = 同特征经典核（从不超越，与理论界一致）", 13.5, False, DARK),
      ("• 栏③ 烟测 Q≈1（逼近精确基态）", 13.5, False, DARK),
      ("• Claim 锁死：同等信息 + 可硬件化", 13.5, True, DARK)])
bar2 = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(5.25),
                          Inches(12.25), Inches(1.15))
bar2.adjustments[0] = 0.14
bar2.fill.solid()
bar2.fill.fore_color.rgb = RGBColor(0xEF, 0xF3, 0xFA)
bar2.line.color.rgb = NAVY
bar2.shadow.inherit = False
tbf = bar2.text_frame
tbf.word_wrap = True
tbf.margin_left = Inches(0.2)
p = tbf.paragraphs[0]
r = p.add_run()
r.text = ("今天的目标：把三条线的物理与算法原理讲清楚——不假设任何量子机器学习背景，"
          "需要的只有保真度、参数化线路这些大家都熟的词汇。")
r.font.size = Pt(15)
r.font.color.rgb = NAVY
r.font.name = FONT
_ea(r)

# ═════════════════════════ S3 物理系统 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "物理系统：SSH-Hubbard 模型与拓扑相", 3)
pic_fit(s, os.path.join(A, "f_hamil.png"), 0.55, 1.15, 6.1, 0.75, center=False)
bullet_block(s, 0.55, 2.1, 5.9, 4.6, [
    (BLUE, [("一维自旋费米子链：", True, DARK), ("胞内跳跃 t₁、胞间跳跃 t₂，加在位 Hubbard 排斥 U", False, DARK)]),
    (RED, [("拓扑相变发生在 t₁ = t₂：", True, DARK), ("t₂ > t₁ 拓扑；t₁ > t₂ 平庸", False, DARK)]),
    (GREEN, [("本项目数据集：", True, DARK), ("(t₁,t₂) 13×13 网格 × U∈[0,4] 7 层 = 1183 点，相边界附近加密", False, DARK)]),
    (None, [("右图：U=0 / 2 / 4 的标签地图，深蓝 = 拓扑（γ_up=π），暗红 = 平庸（γ_up=0），浅灰 = 临界带（不参与训练）；虚线 = 解析边界 t₁=t₂", False, GRAY)]),
], size=15, after=10)
pic_fit(s, os.path.join(A, "label_maps.png"), 6.55, 1.55, 6.35, 3.9)

# ═════════════════════════ S4 标签与纪律 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "标签从哪来：Berry phase，以及无泄漏纪律", 4)
pic_fit(s, os.path.join(A, "f_zak.png"), 0.55, 1.2, 5.6, 0.8, center=False)
bullet_block(s, 0.55, 2.2, 6.0, 4.4, [
    (BLUE, [("标签 = 扭转边界条件下的单粒子 Zak 相", True, DARK), ("（Berry phase，只取 0 或 π）", False, DARK)]),
    (None, [("为什么不用多体 Zak 相：自旋 SU(2) 对称下恒为 0（mod 2π）→ 用单粒子版，与多体拓扑绝热相连", False, DARK)]),
    (RED, [("特征 = L=8 开边界 ED 的 5 个多体标量：", True, DARK), ("能隙 gap4、纠缠熵 ee、二聚化 dimer、占据熵 s_occ、边缘模 lam_half", False, DARK)]),
    (None, [("纠缠熵：", False, DARK), ("S = −Tr ρ_A ln ρ_A（左半链约化密度矩阵）——正是可积系统中已知的拓扑序参量代理", False, GRAY)]),
], size=14.5, after=9)
card(s, 7.0, 1.35, 5.75, 5.0, "无泄漏三源独立（本项目纪律）", NAVY,
     [("", 12, False, DARK),
      ("特征：L=8 OBC 精确对角化", 14, False, DARK),
      ("标签：L=4 元胞 PBC/TBC Berry phase", 14, False, DARK),
      ("量子态：DQAP 电路（栏③）", 14, False, DARK),
      ("三者只共享坐标 (t₁,t₂,U)，", 14, True, DARK),
      ("网格对齐由程序断言（np.allclose）逐轴对账，", 14, False, DARK),
      ("禁止手动重排点集（L 口径坑）。", 14, False, DARK)],
     fill=RGBColor(0xFB, 0xFC, 0xFE))

# ═════════════════════════ S5 核方法白话 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "预备 5 分钟：核方法 = 一张“相似度表”", 5)
card(s, 0.55, 1.3, 5.9, 1.5, "分类器真正需要的只有相似度", BLUE,
     [("给两个样本 x, x′，报一个数 k(x,x′)∈[0,1]：越像越接近 1", 14.5, False, DARK),
      ("SVM 在这张表上找最大间隔分界，全程不看原始数据", 14.5, False, DARK)])
pic_fit(s, os.path.join(A, "f_rbf.png"), 0.8, 3.1, 4.9, 0.8, center=False)
bullet_block(s, 0.55, 4.15, 6.1, 2.4, [
    (BLUE, [("RBF 核：", True, DARK), ("距离越远相似度越低，γ 控制视野半径", False, DARK)]),
    (RED, [("KTA（核-目标对齐）：", True, DARK), ("相似度表和“同类应更像”有多一致——一张表好坏的体检指标", False, DARK)]),
    (None, [("物理信息全部压缩在特征里；决策交给相似度表。", False, GRAY)]),
], size=14.5, after=9)
card(s, 6.9, 1.3, 5.9, 5.2, "为什么这件事值得用量子计算机做？", NAVY,
     [("", 12, False, DARK),
      ("经典特征是 5 维向量；量子计算机可以把每个样本编码进 5 比特的", 14.5, False, DARK),
      ("希尔伯特空间（2⁵ = 32 维振幅 + 相位）", 14.5, True, NAVY),
      ("问题：换一个更大的相似度空间，分类器能多学到什么？", 14.5, False, DARK),
      ("这就是“量子核”要量化的事——下一页看它长什么样", 14.5, False, DARK)],
     fill=RGBColor(0xFB, 0xFC, 0xFE))

# ═════════════════════════ S6 量子核原理 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "量子核：把相似度交给量子线路（Havlíček 2019 配方）", 6)
pic_fit(s, os.path.join(A, "circuit_featuremap.png"), 0.55, 1.1, 7.1, 2.5)
pic_fit(s, os.path.join(A, "f_qkm.png"), 0.55, 3.75, 5.4, 0.7, center=False)
bullet_block(s, 0.55, 4.7, 7.1, 2.2, [
    (BLUE, [("编码：", True, DARK), ("特征值变成旋转角——相当于用数据 x 制备一个脉冲序列，得到态 |φ(x)〉", False, DARK)]),
    (RED, [("相似度 = 两个编码态的保真度", True, DARK), ("——正是量子传感里日常测的那个量", False, DARK)]),
    (None, [("本栏用 exact statevector 模拟＝理想器件极限，无 shot noise、天然半正定", False, GRAY)]),
], size=14.5, after=9)
card(s, 8.0, 1.35, 4.8, 5.0, "对传感背景的翻译", GOLD,
     [("", 12, False, DARK),
      ("特征图 ≈ 用数据参数化的制备脉冲", 14.5, False, DARK),
      ("量子核 ≈ 两次制备的态重叠（fidelity）", 14.5, False, DARK),
      ("训练 ≈ 经典 SVM（量子只出相似度表）", 14.5, False, DARK),
      ("", 10, False, DARK),
      ("文献：Havlíček et al., Nature 567, 209 (2019) “量子核估计器”", 12.5, False, GRAY)],
     fill=RGBColor(0xFD, 0xFB, 0xF2))

# ═════════════════════════ S7 三栏总览 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "实验设计：同一批数据 × 三种引擎（三栏对决）", 7)
pic_fit(s, os.path.join(A, "diagram_three_tracks.png"), 0.9, 1.35, 11.5, 4.9)
tb(s, 0.9, 6.35, 11.5, 0.5,
   [("①② 全网格便宜（statevector 秒级）；③ 逐点变分优化贵（~1.4 小时/点）→ 按协议取样：U=2 主层 + U=0 参照，每层 30 点",
     13.5, False, GRAY, PP_ALIGN.CENTER, 0)])

# ═════════════════════════ S8 栏① 结果 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "栏① 经典基线：这批数据能被经典方法学到什么程度", 8)
pic_fit(s, os.path.join(RC, "fig1_feature_plane.png"), 0.5, 1.3, 6.0, 4.3)
pic_fit(s, os.path.join(RC, "fig4_real_vs_null.png"), 6.9, 1.3, 5.9, 4.3)
bullet_block(s, 0.55, 5.75, 12.2, 1.3, [
    (BLUE, [("classical5 + RBF-SVM：acc = 100%（95% CI [99.65,100]，1092/1092），null = 51.4%；KTA = 62.4%", True, DARK)]),
    (RED, [("单特征 ee（纠缠熵）独自 100%：", True, DARK), ("平庸 ≈0.45 / 拓扑 ≈1.90 —— ee 就是近乎完整的序参量 → 栏①定位为“上界参照”", False, DARK)]),
], size=13.5, after=6)

# ═════════════════════════ S9 栏② 结果 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "栏② 结果：量子核 ≈ 同特征经典核，从不超越", 9)
pic_fit(s, os.path.join(R, "fig_qkm_acc_kta.png"), 0.55, 1.25, 12.2, 4.5)
bullet_block(s, 0.55, 5.9, 12.2, 1.2, [
    (RED, [("强特征 ee+dimer（U=0,2，312 点）：", True, DARK), ("量子核 100% = 经典核 100%（CI [98.8,100]）——携带同等定相信息", False, DARK)]),
    (BLUE, [("弱特征 weak5（全 7 层 U，1092 点）：", True, DARK), ("量子核 89.4% vs 同特征经典 91.8%——追不上 classical5 的 100%；但 KTA 上量子核 16.6% > 经典 12.0%", False, DARK)]),
], size=13.5, after=6)

# ═════════════════════════ S10 决策图 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "栏② 物理验证：分类器学到的边界就是 t₁=t₂", 10)
pic_fit(s, os.path.join(R, "fig_qkm_decision_map.png"), 0.55, 1.3, 12.2, 4.55)
bullet_block(s, 0.55, 6.0, 12.2, 1.0, [
    (GREEN, [("U=0 与 U=2 两层各 156 点全部正确；", True, DARK),
             ("决策边界与解析相变线 t₁=t₂ 精确贴合——量子核学到的是物理，不是噪声", False, DARK)]),
], size=14, after=6)

# ═════════════════════════ S11 增益从哪来 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "怎么读这些数字：增益从哪来，为什么“没有优势空间”不是坏消息", 11)
pic_fit(s, os.path.join(R, "fig_qkm_kernel_scatter.png"), 0.55, 1.25, 7.3, 4.6)
bullet_block(s, 8.05, 1.45, 4.8, 4.6, [
    (BLUE, [("逐对对照：", True, DARK), ("量子相似度与经典相似度总体同向（r=0.35 / 0.57），分支结构来自特征图的二阶交叉项", False, DARK)]),
    (RED, [("Huang–Kueng–Preskill（PRL 2021）：", True, DARK), ("对经典数据 + 平均预测误差，经典模型原则上总能匹配量子模型", False, DARK)]),
    (GOLD, [("Bowles–Ahmed–Schuld (2024)：", True, DARK), ("QML 文献的“优势”存在系统性正向偏倚", False, DARK)]),
    (GREEN, [("所以本项目 claim 锁死：", True, DARK), ("量子核携带同等定相信息 + 全链条可硬件化——诚实且可发表", False, DARK)]),
], size=13.5, after=10)

# ═════════════════════════ S12 DQAP 原理 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "栏③ 原理：DQAP——用参数化线路直接“量子模拟”多体基态", 12)
bullet_block(s, 0.55, 1.2, 6.3, 2.6, [
    (BLUE, [("经典管线的瓶颈：", True, DARK), ("海量量子信息被压缩进“数据 → 经典后处理”环节", False, DARK)]),
    (RED, [("DQAP（数字量子近似模拟）：", True, DARK), ("在量子硬件上逐层构建幺正 U(θ)，直接制备多体基态 |ψ(θ)〉", False, DARK)]),
    (None, [("电路深度 M 控制精度；拓扑信息直接写进态里（极化跳变），不再经经典推断", False, DARK)]),
], size=14.5, after=9)
pic_fit(s, os.path.join(A, "f_dqap.png"), 0.55, 4.05, 6.0, 0.8, center=False)
tb(s, 0.55, 5.0, 6.3, 1.6,
   [("出处：RIKEN（Xie, Seki, Shirakawa, Yunoki），arXiv:2504.07499 (2025)；", 12.5, False, GRAY, PP_ALIGN.LEFT, 4),
    ("右图为本项目对 DQAP 论文 L=4 SSH 例子的独立复现（qiskit）。", 12.5, False, GRAY, PP_ALIGN.LEFT, 0)])
pic_fit(s, os.path.join(QK, "dqap_ssh_L4_reproduce.png"), 7.0, 1.25, 5.9, 4.6)
tb(s, 7.0, 5.95, 5.9, 0.6,
   [("左：能量随层数 M 收敛到精确基态；右：Resta 极化在跨相变时 0.5→0 跳变——拓扑序参量直接可测",
     12, False, GRAY, PP_ALIGN.CENTER, 0)])

# ═════════════════════════ S13 栏③ 进展 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "栏③ 进展：变分基态烟测通过，服务器取样运行中", 13)
pic_fit(s, os.path.join(R, "fig_qkm_track3.png"), 0.55, 1.25, 12.2, 4.3)
bullet_block(s, 0.55, 5.75, 12.2, 1.3, [
    (GOLD, [("一个态、多次读出：", True, DARK), ("fidelity 核 / 单点算符 ⟨Z⟩,⟨n⟩ / 关联矩阵——态到手后全部免费", False, DARK)]),
    (GREEN, [("硬件口径：", True, DARK), ("线路协议 + qiskit 数字模拟；协议硬件无关，可平滑迁移真机（本轮不承诺真机）", False, DARK)]),
], size=13.5, after=6)

# ═════════════════════════ S14 与量子传感的连接 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "这套工具箱和量子传感共享同一套词汇", 14)
pic_fit(s, os.path.join(DESK, "figs", "NVcenter.jpg"), 0.55, 1.4, 5.9, 3.6)
tb(s, 0.55, 5.1, 5.9, 0.4, [("NV 色心磁强计：参数化微波脉冲 + 保真度读出（示意）", 11.5, False, GRAY, PP_ALIGN.CENTER, 0)])
bullet_block(s, 6.9, 1.55, 5.9, 4.6, [
    (BLUE, [("共同语言：", True, DARK), ("参数化量子线路、相干控制、保真度读出——本项目的每个环节都在这个词汇表里", False, DARK)]),
    (RED, [("量子核 = “把保真度当相似度”", True, DARK), ("：传感端的脉冲响应分类、器件标定可类比迁移", False, DARK)]),
    (GOLD, [("拓扑 × 传感：", True, DARK), ("边界态的鲁棒性是两个社区共同的关键词——拓扑材料上的传感方案是自然的交汇点", False, DARK)]),
    (None, [("（以上为展望性讨论，欢迎指正）", False, GRAY)]),
], size=14.5, after=10)

# ═════════════════════════ S15 总结 ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "总结与下一步", 15)
card(s, 0.55, 1.4, 3.95, 3.9, "已完成", GREEN,
     [("• 1183 点全标注数据集", 14, False, DARK),
      ("• 栏①：classical5 100%", 14, False, DARK),
      ("• 栏②：量子核全网格", 14, False, DARK),
      ("   强特征 100%＝经典核", 13, False, GRAY),
      ("   弱特征 89.4% vs 91.8%", 13, False, GRAY),
      ("• DQAP 管线复现 + 烟测 Q≈1", 14, False, DARK)])
card(s, 4.70, 1.4, 3.95, 3.9, "进行中", GOLD,
     [("• 栏③ DQAP 取样", 14, True, DARK),
      ("   U=2 主层 + U=0 参照", 13, False, GRAY),
      ("   每层 30 点，服务器运行", 13, False, GRAY),
      ("• 回收后跑三栏同点对决", 14, False, DARK)])
card(s, 8.85, 1.4, 3.95, 3.9, "下一步", BLUE,
     [("• 三栏同点 apples-to-apples 表", 14, False, DARK),
      ("• 核级混合（w·K_Q+(1−w)·K_C）诊断", 14, False, DARK),
      ("• 诚实 framing 成文：", 14, False, DARK),
      ("   “同等信息 + 可硬件化”", 13, True, NAVY)])
tb(s, 0.55, 5.75, 12.2, 0.9,
   [("致谢：感谢王远峰老师的持续讨论与三栏方案设计；感谢秦琦教授组织本次暑期研究项目。",
     14.5, False, DARK, PP_ALIGN.CENTER, 0)], valign=MSO_ANCHOR.MIDDLE)

# ═════════════════════════ S16 Backup ═════════════════════════
s = prs.slides.add_slide(BLANK)
title_bar(s, "Backup：数据口径、无泄漏协议与平行验证", 16)
bullet_block(s, 0.55, 1.4, 12.2, 5.3, [
    (BLUE, [("L 口径坑：", True, DARK), ("标签按元胞数（L=4 元胞 = 8 sites，PBC/TBC），特征按 site 数（L=8，OBC）——网格对齐由 load_aligned() 逐轴断言，点集永不手动重排", False, DARK)]),
    (RED, [("无泄漏协议：", True, DARK), ("标签唯一来源 = topo[“label”]；特征缩放为全量无监督（fidelity 核与标签无关）；SVM 的 C 在训练折内选；null = 打乱标签 5 次的均值", False, DARK)]),
    (GOLD, [("CI 的诚实说明：", True, DARK), ("栏③取样 30 点 → 每折仅 6 个测试点，精度只能取 6 个离散值（全对 Wilson CI=[64%,100%]，binom_ci）→ 取样层结论靠“三栏同点排序”，不靠单点精度；上下文由①②的全网格免费提供", False, DARK)]),
    (GREEN, [("平行独立验证脚本：", True, DARK), ("QKM.py（经典核家族网格：RBF+poly、C 扫到 1000、ee-gap1 冗余探针）；GNN.py（PennyLane 手写量子核，逐折标准化协议更严）", False, DARK)]),
    (None, [("复现环境：两套 Python（quspin_env / qiskit）+ Julia 1.11（ITensors DMRG），依赖互斥原因与锁定版本见仓库 README", False, GRAY)]),
], size=14, after=12)

OUTP = os.path.join(DESK, "量子机器学习进展汇报_SSH-Hubbard三栏对决_周元熹.pptx")
prs.save(OUTP)
print("SAVED →", OUTP, f"({len(prs.slides.__iter__().__length_hint__() if hasattr(prs.slides,'__length_hint__') else 0)} slides)" if False else f"({len(prs.slides._sldIdLst)} slides)")
