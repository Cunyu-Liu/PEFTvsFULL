# -*- coding: utf-8 -*-
"""Group-meeting PPT builder for RNA-LM substitution-frontier project.

Audience: completely unfamiliar. Story: what / why / where existing fails /
how we solve / evidence / current progress. Microsoft YaHei, 1.5 line spacing,
unified semantic colors (LoRA blue / Full red). Only verified results are shown
as conclusions; in-progress experiments are explicitly marked.
Run: python build_group_meeting_ppt.py
"""
from __future__ import annotations
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
OUT = HERE / "RNA_LM替代前沿_组会汇报_20261210.pptx"

# semantic colors (match figures/rra_style.py)
BLUE = RGBColor(0x0F, 0x4D, 0x92)      # LoRA / key
RED = RGBColor(0xB6, 0x43, 0x42)       # Full / baseline
TEAL = RGBColor(0x42, 0x94, 0x9E)
GREEN = RGBColor(0x8B, 0xCF, 0x8B)
VIOLET = RGBColor(0x9A, 0x4D, 0x8E)
DARK = RGBColor(0x22, 0x22, 0x22)
GREY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def _set_font(run, size, color=DARK, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    # ensure east-asian font
    rPr = run._r.get_or_add_rPr()
    from pptx.oxml.ns import qn
    ea = rPr.find(qn('a:ea'))
    if ea is None:
        ea = rPr.makeelement(qn('a:ea'), {})
        rPr.append(ea)
    ea.set('typeface', FONT)


def add_slide():
    return prs.slides.add_slide(BLANK)


def rect(slide, x, y, w, h, color):
    from pptx.enum.shapes import MSO_SHAPE
    sp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sp.fill.solid(); sp.fill.fore_color.rgb = color
    sp.line.fill.background()
    sp.shadow.inherit = False
    return sp


def textbox(slide, x, y, w, h, lines, size=18, color=DARK, bold=False,
            align=PP_ALIGN.LEFT, spacing=1.5, anchor=MSO_ANCHOR.TOP):
    """lines: list of (text, dict-overrides) or str."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame; tf.word_wrap = True
    tf.vertical_anchor = anchor
    for i, item in enumerate(lines):
        if isinstance(item, tuple):
            text, ov = item
        else:
            text, ov = item, {}
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = ov.get("align", align)
        p.line_spacing = ov.get("spacing", spacing)
        p.space_after = Pt(ov.get("space_after", 4))
        r = p.add_run(); r.text = text
        _set_font(r, ov.get("size", size), ov.get("color", color), ov.get("bold", bold))
    return tb


def title_bar(slide, kicker, title, accent=BLUE):
    rect(slide, 0, 0, SW, Inches(1.15), LIGHT)
    rect(slide, 0, 0, Inches(0.18), Inches(1.15), accent)
    textbox(slide, Inches(0.45), Inches(0.12), Inches(12.4), Inches(0.35),
            [kicker], size=13, color=GREY, bold=True, spacing=1.0)
    textbox(slide, Inches(0.45), Inches(0.42), Inches(12.4), Inches(0.65),
            [title], size=27, color=DARK, bold=True, spacing=1.0)


def footer(slide, idx):
    textbox(slide, Inches(0.45), Inches(7.05), Inches(9), Inches(0.35),
            ["RNA-LM 资源感知适配与模型替代前沿 · 组会汇报 · 2026-12-15"],
            size=10, color=GREY, spacing=1.0)
    textbox(slide, Inches(12.3), Inches(7.05), Inches(0.7), Inches(0.35),
            [str(idx)], size=11, color=GREY, align=PP_ALIGN.RIGHT, spacing=1.0)


def bullets(slide, x, y, w, h, items, size=18, spacing=1.5):
    lines = []
    for it in items:
        if isinstance(it, tuple):
            txt, ov = it
        else:
            txt, ov = it, {}
        ov = dict(ov); ov.setdefault("size", size); ov.setdefault("spacing", spacing)
        lines.append(("•  " + txt, ov))
    return textbox(slide, x, y, w, h, lines, size=size, spacing=spacing)


def pic(slide, path, x, y, w=None, h=None):
    if Path(path).exists():
        return slide.shapes.add_picture(str(path), x, y, width=w, height=h)
    return None


def conclusion_strip(slide, text, color=BLUE):
    rect(slide, Inches(0.45), Inches(6.35), Inches(12.45), Inches(0.6), color)
    textbox(slide, Inches(0.65), Inches(6.42), Inches(12.1), Inches(0.5),
            [("核心结论：" + text, {"color": WHITE, "bold": True, "size": 16})],
            spacing=1.0, anchor=MSO_ANCHOR.MIDDLE)


IDX = 0
def newslide(kicker, title, accent=BLUE):
    global IDX
    IDX += 1
    s = add_slide()
    title_bar(s, kicker, title, accent)
    footer(s, IDX)
    return s

# ---------------------------------------------------------------- 1 封面
s = add_slide(); IDX += 1
rect(s, 0, 0, SW, SH, BLUE)
rect(s, 0, Inches(5.0), SW, Inches(0.06), GREEN)
textbox(s, Inches(0.9), Inches(1.5), Inches(11.5), Inches(1.6),
        ["RNA-LM 资源感知适配与模型替代前沿"], size=40, color=WHITE, bold=True, spacing=1.2)
textbox(s, Inches(0.9), Inches(3.0), Inches(11.5), Inches(1.0),
        ["什么时候更大的 LoRA 模型可以替代更小的 Full-FT 模型？"], size=24, color=RGBColor(0xDD,0xE6,0xF2), spacing=1.3)
textbox(s, Inches(0.9), Inches(5.3), Inches(11.5), Inches(1.6),
        [("模型家族：RiNALMo（micro 33M / mega 148M / 650M）· RNA-Sc（30M / 100M / 300M）", {"size":16,"color":WHITE}),
         ("外部验证：RNA-FM · ERNIE-RNA · SpliceBERT", {"size":16,"color":WHITE}),
         ("组会汇报 · 2026-12-10 · 基于已核实结果（S0 闭合 / S1 进行中）", {"size":14,"color":RGBColor(0xCC,0xD6,0xE6)})],
        spacing=1.5)

# ---------------------------------------------------------------- 2 问题与重要性
s = newslide("研究什么 · 为什么重要", "一个真实的资源分配决策")
bullets(s, Inches(0.55), Inches(1.5), Inches(7.2), Inches(4.6), [
    "RNA 语言模型（RNA-LM）微调成本高：大模型 Full-FT 显存/算力开销大。",
    "实践问题：用「大模型 + LoRA」还是「小模型 + Full-FT」？",
    "现有经验法则（“LoRA 省资源、接近 Full”）缺乏协议对称的边界刻画。",
    ("我们要刻画：替代前沿（substitution frontier）——", {"bold":True,"color":BLUE}),
    "在性能目标 + 标签预算 + 算力预算下，替代何时成立、边界如何随规模/策略/LR/任务/split 变化。",
], size=19)
rect(s, Inches(8.0), Inches(1.6), Inches(4.8), Inches(4.3), LIGHT)
textbox(s, Inches(8.25), Inches(1.85), Inches(4.3), Inches(3.9),
        [("为什么重要", {"bold":True,"size":20,"color":BLUE}),
         ("• 标签昂贵（湿实验标注）", {"size":17}),
         ("• GPU 算力受限", {"size":17}),
         ("• 错误默认 → 浪费预算或性能不足", {"size":17}),
         ("• 需要可泛化的决策规则，而非逐任务试错", {"size":17})], spacing=1.5)
conclusion_strip(s, "不是 PEFT 排行榜，而是协议对称、标签—算力联合约束下的替代边界。")

# ---------------------------------------------------------------- 3 背景
s = newslide("必要背景", "RNA-LM 与两种微调范式")
bullets(s, Inches(0.55), Inches(1.5), Inches(6.1), Inches(4.6), [
    ("RNA-LM：Transformer 编码器，RNA 序列掩码语言建模预训练。", {"bold":True}),
    "下游任务接预测头，微调适配。",
    ("Full-FT：更新全部参数（表达充分，成本高）。", {"color":RED,"bold":True}),
    ("LoRA：冻结主干，注入低秩适配器（rank=8, alpha=4，成本低）。", {"color":BLUE,"bold":True}),
    "两者可达性能与优化成本不同，且依赖学习率/任务/split。",
], size=18)
rect(s, Inches(7.0), Inches(1.6), Inches(5.8), Inches(4.3), LIGHT)
textbox(s, Inches(7.25), Inches(1.85), Inches(5.3), Inches(3.9),
        [("模型阶梯（多家族 × 多尺度）", {"bold":True,"size":19,"color":BLUE}),
         ("RiNALMo：micro 33M → mega 148M → 650M", {"size":16}),
         ("RNA-Sc：30M → 100M → 300M", {"size":16}),
         ("外部：RNA-FM / ERNIE-RNA / SpliceBERT", {"size":16}),
         ("策略：Full-FT vs LoRA（对称 tuned LR）", {"size":16,"bold":True})], spacing=1.5)
conclusion_strip(s, "规模收益不是脱离协议的参数量定律；策略比较必须协议对称。")

# ---------------------------------------------------------------- 4 现有方法失效
s = newslide("现有方法哪里失效", "固定配方比较会系统性高估 LoRA")
pic(s, FIG / "fig3b_fixed_vs_tuned_crossing.png", Inches(0.5), Inches(1.5), h=Inches(4.55))
bullets(s, Inches(6.7), Inches(1.6), Inches(6.1), Inches(4.5), [
    ("固定配方（E1）：76.09% 交点 ratio<1（表观标签节省）。", {"color":RED,"bold":True}),
    ("对称 tuned（F）：降到 53.19%（47 真交点，中位 0.9107）。", {"color":BLUE,"bold":True}),
    "高估约 23 个百分点。",
    "孤立 LR 改变判断：四档 LR 排序稳定率仅 18.31%（04 资产）。",
    "LR/optimizer 失败可造成 apparent PEFT 优势。",
    ("→ 必须对称 validation-only 调参 + 控制 optimizer。", {"bold":True}),
], size=16)
conclusion_strip(s, "固定配方高估 LoRA 标签节省；对称调参后表观优势大幅收缩（已核实 F 资产）。")

# ---------------------------------------------------------------- 5 方法
s = newslide("我们如何解决", "替代前沿：协议对称的联合约束设计")
bullets(s, Inches(0.55), Inches(1.5), Inches(12.3), Inches(4.6), [
    ("干净因子设计：多家族 × 多尺度 × Full/LoRA × 对称 validation-only tuned LR。", {"bold":True,"color":BLUE}),
    "同时记录 actual_n、GPU-hours、峰值显存、checkpoint 体积、推理延迟。",
    ("替代事件定义：候选在预设预算内达到参考性能 + near-match margin；未达标 → right-censoring（不删除/不 impute）。", {"bold":True}),
    "统计：paired-seed bootstrap（20000）+ Holm 多重比较（32 主单元）；等价须预设 TOST，CI 覆盖 0 ≠ 等价。",
    "决策规则：仅用训练前可得特征；leave-one-task-out / leave-one-family-out + 外部 RNAGym/SpliceBERT 验证。",
    "机制：优化可达性 / 表达容量 / retention / 知识调用 / 任务信号阈值——竞争性预测，不写事后相关为因果。",
], size=18)
conclusion_strip(s, "用 right-censoring + near-match 定义替代，用 LOTO/LOFO + 外部验证决策规则泛化。")

# ---------------------------------------------------------------- 6 模型架构
s = newslide("模型架构", "Transformer 编码器 + 任务头 + LoRA 适配器")
rect(s, Inches(0.7), Inches(1.7), Inches(3.0), Inches(3.6), LIGHT)
textbox(s, Inches(0.9), Inches(1.95), Inches(2.6), Inches(3.2),
        [("RNA 序列", {"bold":True,"size":17,"align":PP_ALIGN.CENTER}),
         ("↓ token 化", {"size":14,"align":PP_ALIGN.CENTER,"color":GREY}),
         ("Transformer 编码器", {"bold":True,"size":16,"align":PP_ALIGN.CENTER,"color":BLUE}),
         ("（多层自注意力+FFN）", {"size":13,"align":PP_ALIGN.CENTER,"color":GREY}),
         ("MLM 预训练", {"size":14,"align":PP_ALIGN.CENTER}),
         ("↓ 表示", {"size":14,"align":PP_ALIGN.CENTER,"color":GREY}),
         ("任务预测头", {"bold":True,"size":16,"align":PP_ALIGN.CENTER,"color":TEAL})], spacing=1.4)
bullets(s, Inches(4.2), Inches(1.8), Inches(8.6), Inches(4.3), [
    ("Full-FT：编码器 + 头全部参数更新。", {"color":RED,"bold":True}),
    ("LoRA：冻结编码器，在注意力/FFN 投影注入低秩旁路 W+BA（rank=8, alpha=4）。", {"color":BLUE,"bold":True}),
    "可训练参数：Full ≈ 全部；LoRA ≈ 低秩适配器（远小于主干）。",
    "RiNALMo / RNA-Sc 同为编码器架构，尺度差异体现在层数/隐藏维度。",
    "checkpoint 体积与推理延迟随策略/尺度记录（资源轴）。",
], size=18)
conclusion_strip(s, "LoRA 以低秩适配器换取低成本；是否替代取决于任务/预算/优化，而非参数稀疏本身。")

# ---------------------------------------------------------------- 7 损失函数
s = newslide("损失函数与设计原因", "四任务损失与主指标（源自 runner 契约）")
rows = [
    ("modification", "多标签 BCE", "m6A AUC（label 7）", "多位点修饰检测，类别不平衡 → BCE；m6A 为官方主指标"),
    ("mrl", "MSE 回归", "Pearson r", "翻译效率连续值 → 回归；相关系数衡量排序"),
    ("secondary-structure", "pairalign BCEWithLogits（pos_weight）", "pair F1（val 调阈值）", "碱基对正负极不平衡 → 加权 BCE；F1 兼顾查准查全"),
    ("crispr-off-target", "CrossEntropy（pos_weight）", "PR-AUC（+AUC）", "off-target 稀有正例 → 加权；PR-AUC 对不平衡稳健"),
]
y = Inches(1.55)
rect(s, Inches(0.5), y, Inches(12.35), Inches(0.5), BLUE)
for x, w, t in [(0.55,2.3,"任务"),(2.9,3.5,"损失"),(6.5,2.6,"主指标"),(9.2,3.6,"设计原因")]:
    textbox(s, Inches(x), y+Emu(20000), Inches(w), Inches(0.45), [(t,{"color":WHITE,"bold":True,"size":15})], spacing=1.0)
y = Inches(2.05)
for i,(task,loss,metric,why) in enumerate(rows):
    if i % 2 == 0:
        rect(s, Inches(0.5), y, Inches(12.35), Inches(0.92), LIGHT)
    textbox(s, Inches(0.55), y+Emu(30000), Inches(2.3), Inches(0.85), [(task,{"bold":True,"size":14})], spacing=1.1)
    textbox(s, Inches(2.9), y+Emu(30000), Inches(3.5), Inches(0.85), [(loss,{"size":13})], spacing=1.1)
    textbox(s, Inches(6.5), y+Emu(30000), Inches(2.6), Inches(0.85), [(metric,{"size":13,"color":BLUE})], spacing=1.1)
    textbox(s, Inches(9.2), y+Emu(30000), Inches(3.6), Inches(0.85), [(why,{"size":12})], spacing=1.1)
    y += Inches(0.92)
textbox(s, Inches(0.55), Inches(6.0), Inches(12.3), Inches(0.5),
        [("收敛协议：best-validation checkpoint，patience=3，min_delta=0.02；训练至验证指标不再改善（非固定步数）。",{"size":14,"color":GREY})], spacing=1.2)
conclusion_strip(s, "损失/指标按任务信号与类别不平衡设计；收敛由验证平台期判定，保留完整学习曲线。")

# ---------------------------------------------------------------- 8 数据
s = newslide("训练与测评数据", "BEACON 四核心任务 · 双 split · 标签预算")
bullets(s, Inches(0.55), Inches(1.5), Inches(6.2), Inches(4.6), [
    ("四核心任务：modification / mrl / secondary-structure / crispr-off-target。", {"bold":True}),
    ("双 split：random 与 family（family 更保守，检验泛化/泄漏）。", {"bold":True}),
    "标签预算：n = 1000 / 2000 / 3000（actual_n 以结果为准）。",
    "主种子 17/29/43；确认种子 101/127。",
    "数据/模型 manifest 固化 SHA（core_data/model_manifest_20261207.json）。",
], size=18)
rect(s, Inches(7.0), Inches(1.6), Inches(5.8), Inches(4.3), LIGHT)
textbox(s, Inches(7.25), Inches(1.85), Inches(5.3), Inches(3.9),
        [("数据治理", {"bold":True,"size":19,"color":BLUE}),
         ("• validation-only 选 LR，禁 test 调参", {"size":16}),
         ("• 低信号 floor 与排除规则预先声明", {"size":16}),
         ("• NA / 右删失 / 不可判独立标记", {"size":16}),
         ("• 许可证审计：公开 release blocker 已记录", {"size":16}),
         ("（bpRNA / Optimus-GEO / MultiRM 上游条款）", {"size":13,"color":GREY})], spacing=1.5)
conclusion_strip(s, "random/family 双 split + 预注册排除规则，防止把泄漏/低信号当成替代。")

# ---------------------------------------------------------------- 9 实验设计
s = newslide("实验设计矩阵", "六比较 · 808 格 · 七阶段")
bullets(s, Inches(0.55), Inches(1.5), Inches(6.3), Inches(4.6), [
    ("核心比较 C1–C4（RiNALMo / RNA-Sc 跨尺度 Full vs LoRA）：", {"bold":True}),
    "C1 650M LoRA vs mega Full；C2 mega LoRA vs micro Full",
    "C3 300M LoRA vs 100M Full；C4 100M LoRA vs 30M Full",
    ("外部 C5/C6：RNA-FM / ERNIE-RNA LoRA vs micro Full。", {"bold":True}),
    "总预算 808 jobs，约 320–720 GPU-hours。",
], size=17)
rect(s, Inches(7.1), Inches(1.6), Inches(5.7), Inches(4.3), LIGHT)
textbox(s, Inches(7.35), Inches(1.8), Inches(5.2), Inches(4.0),
        [("七阶段（依赖门控）", {"bold":True,"size":18,"color":BLUE}),
         ("S0 LR 校准（120）✅ 闭合", {"size":15,"color":GREEN}),
         ("S1 核心标签曲线（288）✅ 闭合", {"size":15,"color":GREEN}),
         ("S2 全量参考（80）✅ 闭合", {"size":15,"color":GREEN}),
         ("S3 确认（128）🔄 65 / S4 外部（72）🔄 60", {"size":15}),
         ("S5 机制（96）🔄 62 / S6 受控计时（24）✅ 闭合", {"size":15})], spacing=1.5)
conclusion_strip(s, "阶段合同：S0 闭合后才定稿 808 格并启动 S1/S2；下游依赖门控，不提前宣称。")

# ---------------------------------------------------------------- 10 核心结果① S0
s = newslide("核心结果 ①（已核实）", "S0 学习率校准闭合：替代前沿的协议基础")
bullets(s, Inches(0.55), Inches(1.5), Inches(7.0), Inches(4.6), [
    ("120/120 格 CONVERGED，0 发散。", {"bold":True,"color":GREEN,"size":22}),
    ("40/40 model×strategy×task×split key 选定唯一 LR。", {"bold":True,"size":20}),
    "validation-only 选择（best_val_metric 最大化），无 test 泄漏。",
    "tie-break：lower LR → earlier checkpoint（预注册）。",
    "双机并发（主机 :29375 + 辅机 :29874），canonical 聚合选表。",
    "示例：modification LoRA 选 1e-3、Full 选 1e-4（LoRA 需更高 LR）。",
], size=18)
rect(s, Inches(7.8), Inches(1.7), Inches(5.0), Inches(4.0), LIGHT)
textbox(s, Inches(8.05), Inches(1.95), Inches(4.5), Inches(3.6),
        [("为什么关键", {"bold":True,"size":19,"color":BLUE}),
         ("对称 tuned LR 是替代比较的前提；", {"size":16}),
         ("S0 闭合消除“孤立 LR 改变判断”的混淆，", {"size":16}),
         ("使 S1 的 Full/LoRA 比较协议对称。", {"size":16}),
         ("source: rnasc_lr_selection_20261207.json", {"size":12,"color":GREY})], spacing=1.5)
conclusion_strip(s, "S0 闭合（120/120，40 key）为替代前沿提供协议对称的 LR 基础。")

# ---------------------------------------------------------------- 11 核心结果② F crossing
s = newslide("核心结果 ②（已核实 preliminary）", "对称调参收缩表观标签节省")
pic(s, FIG / "fig3b_fixed_vs_tuned_crossing.png", Inches(0.5), Inches(1.5), h=Inches(4.55))
bullets(s, Inches(6.7), Inches(1.7), Inches(6.1), Inches(4.3), [
    ("固定配方 76.09% → 对称 tuned 53.19%（ratio<1）。", {"bold":True,"color":BLUE}),
    "F 47 真交点，中位 ratio 0.9107。",
    "每 task-split 一对点（红=fixed，蓝=tuned）。",
    "ratio=1 虚线：无节省；<1 为标签节省。",
    ("preliminary case study，不作跨家族通用结论。", {"color":GREY,"size":14}),
], size=16)
conclusion_strip(s, "固定配方高估 LoRA 标签节省约 23 个百分点（已核实 F 资产，source SHA e13aaeb4）。")

# ---------------------------------------------------------------- 12 核心结果③ 替代前沿（C1–C4 已核实）
s = newslide("核心结果 ③（S2 闭合 · 前沿 C1–C4 已核实）", "替代前沿：替代是任务条件化的，非普遍")
fr = [
    ("C1", "650M LoRA vs mega Full", "modification · random", "0.0068", "3/3 达标 ✓", GREEN),
    ("C1", "650M LoRA vs mega Full", "modification · family", "0.0040*", "3/3（1 低信号）✓", GREEN),
    ("C1", "650M LoRA vs mega Full", "SSP · random/family", "0.093", "3/3 达标 ✓", GREEN),
    ("C2", "mega LoRA vs micro Full", "SSP · family", "0.093", "3/3（2 低信号）✓", GREEN),
    ("C3", "300M LoRA vs 100M Full", "modification · random", "0.0033", "1/3（2 右删失）✓", TEAL),
    ("C1/C2", "mrl · C2 modification", "—", "—", "右删失 0/3", RED),
]
y = Inches(1.55)
rect(s, Inches(0.5), y, Inches(12.35), Inches(0.5), BLUE)
for x,w,t in [(0.55,0.9,"对比"),(1.5,3.6,"候选 vs 参考"),(5.2,3.0,"任务 · split"),(8.3,1.6,"中位 ratio"),(10.0,2.8,"达标情况")]:
    textbox(s, Inches(x), y+Emu(20000), Inches(w), Inches(0.45), [(t,{"color":WHITE,"bold":True,"size":14})], spacing=1.0)
y = Inches(2.05)
for i,(cid,cmp,ts,ratio,reach,col) in enumerate(fr):
    if i%2==0: rect(s, Inches(0.5), y, Inches(12.35), Inches(0.62), LIGHT)
    textbox(s, Inches(0.55), y+Emu(18000), Inches(0.9), Inches(0.55), [(cid,{"bold":True,"size":14})], spacing=1.0)
    textbox(s, Inches(1.5), y+Emu(18000), Inches(3.6), Inches(0.55), [(cmp,{"size":13})], spacing=1.0)
    textbox(s, Inches(5.2), y+Emu(18000), Inches(3.0), Inches(0.55), [(ts,{"size":13})], spacing=1.0)
    textbox(s, Inches(8.3), y+Emu(18000), Inches(1.6), Inches(0.55), [(ratio,{"size":14,"bold":True,"color":col})], spacing=1.0)
    textbox(s, Inches(10.0), y+Emu(18000), Inches(2.8), Inches(0.55), [(reach,{"size":13,"color":col})], spacing=1.0)
    y += Inches(0.62)
textbox(s, Inches(0.55), Inches(5.95), Inches(12.3), Inches(0.75),
        [("ratio = 候选达标 actual_n / 参考真实全量 actual_n（按任务，amendment_20261215 修正旧 20000）；<1 = 节省。near-match 0.02，右删失不填补。",{"size":12,"color":GREY}),
         ("6 单元 Holm<0.05 显著（含 C3 跨家族重复 ✓）；* family 一种子参考低于 floor → 低信号。crispr 参考低于 floor → 仅描述；C4 余任务右删失。完整图 fig2_frontier。",{"size":12,"color":GREY})], spacing=1.25)
conclusion_strip(s, "替代任务条件化：6 单元 Holm 显著（C1 modification/SSP、C2 SSP、C3 modification 跨家族）；mrl 右删失、crispr 低信号仅描述——与预注册假设一致。")

# ---------------------------------------------------------------- 13 机制与 OOD
s = newslide("机制与 OOD 证据", "竞争性机制签名 + 外部泛化（部分 preliminary）")
bullets(s, Inches(0.55), Inches(1.5), Inches(6.2), Inches(4.6), [
    ("机制（须区分，不写因果）：", {"bold":True,"color":BLUE}),
    "优化可达性（LR/optimizer）vs 表达容量（rank）vs retention vs 知识调用 vs 任务信号阈值。",
    "G 资产：11 task-splits × 36 cells 任务条件化交互（preliminary）。",
    "S5 机制探针（update energy / 表示漂移 / retention / 秩谱）62 格积累中。",
], size=17)
rect(s, Inches(7.0), Inches(1.6), Inches(5.8), Inches(4.3), LIGHT)
textbox(s, Inches(7.25), Inches(1.85), Inches(5.3), Inches(3.9),
        [("OOD / 外部泛化", {"bold":True,"size":19,"color":BLUE}),
         ("• family split（更保守）检验泄漏", {"size":16}),
         ("• SpliceBERT 外部 near-match（04 资产）", {"size":16}),
         ("• leave-one-task/family-out 决策规则", {"size":16}),
         ("• S4 RNA-FM/ERNIE-RNA 外部验证 60 格积累中", {"size":16}),
         ("random 有效而 family 失效 → 利用泄漏", {"size":14,"color":GREY})], spacing=1.5)
conclusion_strip(s, "机制须产生竞争性预测；OOD/外部验证限定推荐边界，不把描述性交互写成因果。")

# ---------------------------------------------------------------- 14 进度
s = newslide("目前做到什么程度", "进度看板（2026-12-15）")
rows = [
    ("S0 LR 校准", "120/120 CONVERGED，40/40 key", "✅ 闭合", GREEN),
    ("S1 核心曲线", "288/288 CONVERGED", "✅ 闭合", GREEN),
    ("S2 全量参考", "80/80 CONVERGED（真实全量 N）", "✅ 闭合", GREEN),
    ("S6 受控计时", "24/24 CONVERGED", "✅ 闭合", GREEN),
    ("S3 稳健性", "65（3 主种子 + 确认种子 101/127 积累）", "🔄 进行中", BLUE),
    ("S4 外部 / S5 机制", "S4 60 · S5 62", "🔄 进行中", BLUE),
    ("canonical 分析", "label_curves + frontier C1–C4（分母修正）", "✅ 已核实", GREEN),
    ("E1/F/G", "原课题闭合资产", "✅ preliminary", GREEN),
]
y = Inches(1.55)
for i,(a,b,c,col) in enumerate(rows):
    if i % 2 == 0:
        rect(s, Inches(0.5), y, Inches(12.35), Inches(0.66), LIGHT)
    textbox(s, Inches(0.6), y+Emu(20000), Inches(3.2), Inches(0.6), [(a,{"bold":True,"size":16})], spacing=1.0)
    textbox(s, Inches(3.9), y+Emu(20000), Inches(6.0), Inches(0.6), [(b,{"size":15})], spacing=1.0)
    textbox(s, Inches(10.0), y+Emu(20000), Inches(2.8), Inches(0.6), [(c,{"size":15,"color":col,"bold":True})], spacing=1.0)
    y += Inches(0.66)
textbox(s, Inches(0.55), Inches(6.35), Inches(12.3), Inches(0.5),
        [("双机训练：主机 9 worker + 辅机 19 worker，待跑格奇偶分流填充显存，结果自动 sync→主机 canonical（总 703）。",{"size":14,"color":GREY})], spacing=1.2)
conclusion_strip(s, "S0/S1/S2/S6 闭合，前沿 C1–C4 已核实（6 单元 Holm 显著含 C3 跨家族）；S3/S4/S5 收尾，5 种子稳健性与决策规则待补全。")

# ---------------------------------------------------------------- 15 结论
s = newslide("结论（仅已验证）", "我们现在能确定地说什么")
bullets(s, Inches(0.55), Inches(1.6), Inches(12.3), Inches(4.4), [
    ("① 固定配方比较系统性高估 LoRA 标签节省（76.09%→53.19%，已核实 F）。", {"bold":True,"color":BLUE,"size":20}),
    ("② 孤立学习率会改变 Full/LoRA 判断（排序稳定率 18.31%，04 资产）。", {"bold":True,"size":20}),
    ("③ 对称 validation-only LR 校准已闭合（S0 120/120，40 key），替代比较协议基础确立。", {"bold":True,"size":20}),
    ("④ 替代任务条件化（前沿 C1–C4 已核实）：6 单元 Holm 显著——C1 modification（ratio 0.004–0.007）、C1/C2 SSP（~0.093）、C3 modification random（0.003，跨家族重复）；mrl 右删失、crispr 低信号仅描述。", {"bold":True,"size":19}),
    ("不能说的：LoRA 普遍替代 Full、统计等价、单一因果机制、通用 scale law。", {"color":RED,"bold":True,"size":18}),
], size=20, spacing=1.5)
conclusion_strip(s, "结论严格限定在已 canonical/proof 的证据内；竞争性解释与转向条件保留。")

# ---------------------------------------------------------------- 16 待讨论
s = newslide("待讨论问题", "竞争性解释 · 转向规则 · 下一步")
bullets(s, Inches(0.55), Inches(1.5), Inches(6.2), Inches(4.6), [
    ("竞争性解释（需区分）：", {"bold":True,"color":BLUE}),
    "优化可达性 vs 容量 vs retention vs 任务信号 vs split 泄漏。",
    ("转向规则（预注册）：", {"bold":True,"color":RED}),
    "对称 LR 后替代消失 → 优化感知资源适配；",
    "单家族成立 → 降级 preliminary；仅标签有效 → 放弃算力替代主张。",
], size=17)
rect(s, Inches(7.0), Inches(1.6), Inches(5.8), Inches(4.3), LIGHT)
textbox(s, Inches(7.25), Inches(1.85), Inches(5.3), Inches(3.9),
        [("下一步", {"bold":True,"size":19,"color":BLUE}),
         ("1. S1/S2 闭合 → canonical 替代前沿", {"size":16}),
         ("2. S3 确认 + S4 外部验证", {"size":16}),
         ("3. S5 机制 + S6 受控计时", {"size":16}),
         ("4. 决策规则 LOTO/LOFO + 基线比较", {"size":16}),
         ("5. 论文/补充材料/复现包", {"size":16})], spacing=1.5)
conclusion_strip(s, "一个月内以真实证据形成正结果；任何主结果不支持正向替代即停止该主线，不包装负结果。")

# ---------------------------------------------------------------- 17 逻辑链
s = newslide("论文逻辑链", "把已验证结论串成一条论证")
chain = [
    ("问题", "大模型 LoRA 何时替代小模型 Full-FT？", BLUE),
    ("失效", "固定配方高估节省 76.09%→53.19%；LR 混淆（18.31%）", RED),
    ("方法", "协议对称 + 联合约束 + right-censoring 替代前沿", TEAL),
    ("证据", "S0/S1/S2/S6 闭合 + 前沿 C1–C4（6 单元 Holm 显著含 C3 跨家族）", GREEN),
    ("边界", "任务条件化；算力替代/决策规则泛化待验证（5 种子稳健性收尾）", VIOLET),
]
y = Inches(1.7)
for i,(k,v,col) in enumerate(chain):
    rect(s, Inches(0.7), y, Inches(2.0), Inches(0.82), col)
    textbox(s, Inches(0.7), y+Emu(60000), Inches(2.0), Inches(0.7), [(k,{"color":WHITE,"bold":True,"size":19,"align":PP_ALIGN.CENTER})], spacing=1.0, anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, Inches(3.0), y+Emu(60000), Inches(9.6), Inches(0.75), [(v,{"size":18})], spacing=1.1, anchor=MSO_ANCHOR.MIDDLE)
    if i < len(chain)-1:
        textbox(s, Inches(1.5), y+Inches(0.82), Inches(0.5), Inches(0.25), [("↓",{"size":16,"color":GREY,"align":PP_ALIGN.CENTER})], spacing=1.0)
    y += Inches(1.02)
conclusion_strip(s, "问题→失效→方法→证据→边界：每一步绑定 canonical source，未完成环节明确标注。")

# ---------------------------------------------------------------- 附录 A
s = newslide("附录 A", "S0 选定 LR 示例（完整 40 key 见 rnasc_lr_selection_20261207.csv）")
rows = [
    ("RNA-Sc-100M", "modification", "random", "Full 1e-4 / LoRA 1e-3"),
    ("RNA-Sc-100M", "modification", "family", "Full 1e-4 / LoRA 1e-3"),
    ("RNA-Sc-100M", "mrl", "random", "Full 1e-5 / LoRA 1e-4"),
    ("RNA-Sc-100M", "crispr-off-target", "family", "Full 1e-5 / LoRA 1e-3"),
]
y = Inches(1.6)
rect(s, Inches(0.5), y, Inches(12.35), Inches(0.5), BLUE)
for x,w,t in [(0.6,2.6,"模型"),(3.3,3.3,"任务"),(6.7,2.2,"split"),(9.0,3.8,"选定 LR")]:
    textbox(s, Inches(x), y+Emu(20000), Inches(w), Inches(0.45), [(t,{"color":WHITE,"bold":True,"size":15})], spacing=1.0)
y = Inches(2.1)
for i,(m,t,sp,lr) in enumerate(rows):
    if i%2==0: rect(s, Inches(0.5), y, Inches(12.35), Inches(0.6), LIGHT)
    for x,w,v in [(0.6,2.6,m),(3.3,3.3,t),(6.7,2.2,sp),(9.0,3.8,lr)]:
        textbox(s, Inches(x), y+Emu(20000), Inches(w), Inches(0.55), [(v,{"size":14})], spacing=1.0)
    y += Inches(0.6)
textbox(s, Inches(0.55), Inches(5.2), Inches(12.3), Inches(1.0),
        [("选择信号：best_val_metric 最大化（AUC/Pearson r/F1/PR-AUC）；validation loss 仅作收敛与后备。",{"size":15}),
         ("source: queue/rnasc_lr_selection_20261207.csv（S0 闭合，40/40 key，0 发散）。",{"size":13,"color":GREY})], spacing=1.5)

# ---------------------------------------------------------------- 附录 B
s = newslide("附录 B", "E1/F/G preliminary 资产与复用边界")
bullets(s, Inches(0.55), Inches(1.5), Inches(12.3), Inches(4.6), [
    ("E1：426/426 结果 + proof；探索性 capacity–adaptation 成本层（同时变规模/策略/固定 LR）。", {"size":17}),
    ("F：198 closed；tuned-reference 47 真交点、中位 0.9107、53.19%<1（主文成本边界）。", {"size":17}),
    ("G：11 task-splits × 36 cells；任务条件化交互假设（3 seeds 描述性）。", {"size":17}),
    ("复用边界：不作策略因果、统计等价、跨家族通用替代率、单一机制。", {"color":RED,"bold":True,"size":17}),
    ("source: 最终投稿交付_20261124/assets + analysis_deep_20261129/f_crossing（SHA e13aaeb4）。", {"size":13,"color":GREY}),
], size=17, spacing=1.5)
conclusion_strip(s, "E1/F/G 为假设生成与协议模板，不覆盖新主实验；近匹配/CI 覆盖零不改写为等价。")

# ---------------------------------------------------------------- 附录 C
s = newslide("附录 C", "资源轴 · 许可证 · 复现")
bullets(s, Inches(0.55), Inches(1.5), Inches(6.2), Inches(4.6), [
    ("资源轴记录：actual_n、GPU-hours（受控计时）、峰值显存、checkpoint、推理延迟、steps/tokens。", {"size":16}),
    "共享 GPU wall-time 仅作探索性描述（S6 受控计时除外）。",
    ("复现：runner 契约 + 队列 SHA + 独立 test-only proof + canonical manifest。", {"size":16}),
], size=16)
rect(s, Inches(7.0), Inches(1.6), Inches(5.8), Inches(4.3), LIGHT)
textbox(s, Inches(7.25), Inches(1.85), Inches(5.3), Inches(3.9),
        [("许可证（公开 release blocker）", {"bold":True,"size":18,"color":RED}),
         ("• bpRNA-1m：无明确 LICENSE", {"size":15}),
         ("• Optimus/GEO：GPL-3.0", {"size":15}),
         ("• MultiRM：需核上游条款", {"size":15}),
         ("• multimolecule 端口：AGPL-3.0", {"size":15}),
         ("内部训练可用；公开 release 待清障", {"size":14,"color":GREY})], spacing=1.5)
conclusion_strip(s, "每个数字绑定 canonical source 与 SHA；公开 release 前清除许可证 blocker。")

prs.save(OUT)
print("saved:", OUT, "slides:", len(prs.slides._sldIdLst))