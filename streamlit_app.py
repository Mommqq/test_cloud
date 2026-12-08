"""Cloud-DIC 数据集全景与模拟云库构建汇报 Demo 页面。"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
ASSETS_DIR = REPO_ROOT / "demo_assets"
MANIFEST_PATH = ASSETS_DIR / "showcase_manifest.json"


@st.cache_data(show_spinner=False)
def load_showcase() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_image(rel_path: str) -> Image.Image:
    return Image.open(REPO_ROOT / rel_path).convert("RGB")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .hero-box {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #1d4ed8 100%);
            color: #f8fafc;
            padding: 1.6rem 1.9rem;
            border-radius: 14px;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        .hero-box h1 {
            margin: 0 0 0.45rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            color: #ffffff;
        }
        .hero-box p {
            margin: 0;
            font-size: 0.98rem;
            color: #dbeafe;
            line-height: 1.55;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-top: 4px solid #2563eb;
            border-radius: 10px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-label {
            font-size: 0.82rem;
            color: #64748b;
            font-weight: 600;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f172a;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.3rem;
        }
        .step-card {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-left: 4px solid #0284c7;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }
        .step-title {
            font-weight: 700;
            color: #0f172a;
            font-size: 0.96rem;
            margin-bottom: 0.25rem;
        }
        .step-desc {
            color: #334155;
            font-size: 0.88rem;
            line-height: 1.55;
            margin: 0;
        }
        .badge-single {
            display: inline-block;
            background: #fef3c7;
            color: #92400e;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .badge-multi {
            display: inline-block;
            background: #dcfce7;
            color: #166534;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .badge-pass {
            display: inline-block;
            background: #dcfce7;
            color: #15803d;
            padding: 2px 8px;
            border-radius: 6px;
            font-size: 0.78rem;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(col, label: str, value: str, sub: str, accent: str = "#2563eb") -> None:
    col.markdown(
        f"""
        <div class="kpi-card" style="border-top-color:{accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sample_group(sample: dict) -> None:
    badge = (
        '<span class="badge-single">单图 · 无同场景参考 (oracle_y = 0)</span>'
        if sample["is_single"]
        else f'<span class="badge-multi">多图 · {sample["oracle_y_count"]} 张配对参考帧 (oracle_y)</span>'
    )
    metrics_txt = ""
    cm = sample.get("copy_y1_metrics")
    if isinstance(cm, dict) and "psnr" in cm:
        metrics_txt = (
            f" &nbsp;|&nbsp; **Copy-Y1 相关性基线**："
            f"PSNR `{cm['psnr']:.2f} dB` · LPIPS `{cm['lpips_alex']:.4f}` · DISTS `{cm['dists']:.4f}`"
        )
    st.markdown(
        f"**{sample['label']}** &nbsp; {badge}<br>"
        f"<span style='font-size:0.83rem;color:#475569;'>"
        f"样本 ID：`{sample['sample_id']}` &nbsp;|&nbsp; 协议组：`{sample['protocol_group']}`"
        f" &nbsp;|&nbsp; 来源：`{sample['source_dataset']}`</span>{metrics_txt}",
        unsafe_allow_html=True,
    )
    oracle_imgs = sample.get("oracle_imgs", [])
    if not oracle_imgs:
        c1, c2 = st.columns([1, 2.2])
        with c1:
            st.image(
                load_image(sample["target_img"]),
                caption="目标图 target_x (384×384)",
                use_container_width=True,
            )
        with c2:
            st.info(
                "该样本属于 **单图场景（无同场景参考图）**。\n\n"
                "- 云端检索时只可能匹配到不相关的公共干扰图；\n"
                "- 用于验证模型在**零相关场景**下能否通过相关性阈值自动关闭参考分支，实现无退化的单图重建。"
            )
    else:
        n_cols = 1 + len(oracle_imgs)
        cols = st.columns(n_cols)
        cols[0].image(
            load_image(sample["target_img"]),
            caption="目标图 target_x (待压缩)",
            use_container_width=True,
        )
        for i, yp in enumerate(oracle_imgs):
            cols[i + 1].image(
                load_image(yp),
                caption=f"配对参考帧 oracle_y[{i + 1}]",
                use_container_width=True,
            )
    st.divider()


def tab_overview() -> None:
    st.subheader("1. 数据集五划分全景对照表")
    st.markdown(
        "本数据集（`cloud-dataset`，profile：`expanded_paper_scale_clean`）统一裁切为 **`384×384` 无损 PNG**（另含 40 张 `1024×1024` 拼图压力测试图），"
        "涵盖 **9 个公开数据集** 与 **4 类典型视觉关联场景**（单图、连拍、多视角、车载/室内双目）。"
    )

    split_df = pd.DataFrame(
        [
            {
                "划分名称": "训练集 (train)",
                "磁盘总 PNG": 16657,
                "Manifest 记录 / 目标数": "6,075 实体 (16,657 图)",
                "单图数": "2,944 实体 (2,944 图)",
                "多图数": "3,131 实体 (13,713 图)",
                "包含数据源": "DTU (6,664), Cityscapes (5,950), Flickr2K (2,144), HDR+ (1,099), DIV2K (800)",
                "核心用途": "阶段一/二模型训练，严禁与验证/测试实体重叠",
            },
            {
                "划分名称": "验证集 (val)",
                "磁盘总 PNG": 3168,
                "Manifest 记录 / 目标数": "251 目标图 target_x",
                "单图数": "100 (39.8%)",
                "多图数": "151 (60.2%)",
                "包含数据源": "Cityscapes (100), Flickr2K (100), DTU (30), HDR+ (21)",
                "核心用途": "调参、早停、阈值标定与各阶段消融验证",
            },
            {
                "划分名称": "域内测试 (test_indomain)",
                "磁盘总 PNG": 5501,
                "Manifest 记录 / 目标数": "264 目标图 target_x",
                "单图数": "124 (47.0%)",
                "多图数": "140 (53.0%)",
                "包含数据源": "DIV2K (100), HDR+ (80), DTU (60), Kodak (24)",
                "核心用途": "论文主实验域内 RD 曲线与经典基准对比",
            },
            {
                "划分名称": "跨库 OOD 测试 (test_ood)",
                "磁盘总 PNG": 1344,
                "Manifest 记录 / 目标数": "522 目标图 target_x",
                "单图数": "0 (0.0%)",
                "多图数": "522 (100.0%)",
                "包含数据源": "KITTI Stereo (200), Cityscapes OOD (200), ETH3D (72), InStereo2K (50)",
                "核心用途": "跨传感器、跨城市、跨视差泛化能力评估",
            },
            {
                "划分名称": "公共云端干扰库 (gallery_public)",
                "磁盘总 PNG": 3290,
                "Manifest 记录 / 目标数": "4,643 入库索引 (含 1,353 存量帧)",
                "单图数": "3,290 公共干扰图",
                "多图数": "1,353 非目标存量参考帧",
                "包含数据源": "清洗后公开干扰图 + 域内/OOD 非目标帧",
                "核心用途": "构建 FAISS HNSW 模拟云库，评测真实检索场景",
            },
            {
                "划分名称": "高分拼图压力测 (tiling_1024)",
                "磁盘总 PNG": 40,
                "Manifest 记录 / 目标数": "40 张 (1024×1024)",
                "单图数": "40",
                "多图数": "0",
                "包含数据源": "DIV2K Val (20), ETH3D Test (20)",
                "核心用途": "验证大图分块编解码与边界拼接一致性",
            },
        ]
    )
    st.dataframe(split_df, use_container_width=True, hide_index=True)

    st.info(
        "**关键设计说明：为什么 `png_pool/val` 磁盘上有 3,168 张 PNG，但验证集目标图是 251 张？**\n\n"
        "- 以 **DTU** 为例，验证文件夹中共有 **2,352 张** PNG（同一物体的多视角/多光照拍摄）。若全部计入验证分，单一物体集将淹没其它场景并导致同实体刷分。\n"
        "- 因此 `val_manifest.json` 严格按实体抽样 **251 张 `target_x`**（Cityscapes 100 + Flickr2K 100 + DTU 30 + HDR+ 21），"
        "其余 **2,917 张**作为配对参考图 `oracle_y_paths` 供后续多图检索与边信息融合使用；阶段 1A 纯单图编码器只评测这 251 张 `target_x`。"
    )

    st.subheader("2. 各评估划分的单图 vs 多图结构分布")
    c1, c2 = st.columns(2)
    with c1:
        eval_dist = pd.DataFrame(
            [
                {"划分": "验证集 Val (251)", "类型": "单图 (oracle_y=0)", "样本数": 100},
                {"划分": "验证集 Val (251)", "类型": "多图 (oracle_y≥1)", "样本数": 151},
                {"划分": "域内测试 Test (264)", "类型": "单图 (oracle_y=0)", "样本数": 124},
                {"划分": "域内测试 Test (264)", "类型": "多图 (oracle_y≥1)", "样本数": 140},
                {"划分": "跨库 OOD (522)", "类型": "单图 (oracle_y=0)", "样本数": 0},
                {"划分": "跨库 OOD (522)", "类型": "多图 (oracle_y≥1)", "样本数": 522},
            ]
        )
        chart1 = (
            alt.Chart(eval_dist)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("划分:N", sort=["验证集 Val (251)", "域内测试 Test (264)", "跨库 OOD (522)"], axis=alt.Axis(labelAngle=0)),
                y=alt.Y("样本数:Q", title="目标图 target_x 数量"),
                color=alt.Color(
                    "类型:N",
                    scale=alt.Scale(domain=["单图 (oracle_y=0)", "多图 (oracle_y≥1)"], range=["#f59e0b", "#2563eb"]),
                ),
                tooltip=["划分", "类型", "样本数"],
            )
            .properties(height=300, title="三大评估集：单图 vs 多图样本占比")
        )
        st.altair_chart(chart1, use_container_width=True)

    with c2:
        train_dist = pd.DataFrame(
            [
                {"数据源": "DTU MVS", "图像数": 6664, "模式": "多图实体 (17)"},
                {"数据源": "Cityscapes", "图像数": 5950, "模式": "多图双目 (2,975对)"},
                {"数据源": "Flickr2K", "图像数": 2144, "模式": "单图 (2,144)"},
                {"数据源": "HDR+ Full", "图像数": 1099, "模式": "多图连拍 (139组)"},
                {"数据源": "DIV2K", "图像数": 800, "模式": "单图 (800)"},
            ]
        )
        chart2 = (
            alt.Chart(train_dist)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("数据源:N", sort="-x", title=None),
                x=alt.X("图像数:Q", title="训练集图像数量 (总计 16,657)"),
                color=alt.Color("模式:N", legend=alt.Legend(orient="bottom")),
                tooltip=["数据源", "模式", "图像数"],
            )
            .properties(height=300, title="训练集 16,657 张图像按场景分布")
        )
        st.altair_chart(chart2, use_container_width=True)


def tab_validation_251(showcase: dict) -> None:
    st.subheader("验证集 251 张精确拆解（100 单图 + 151 多图）")
    st.markdown(
        "`val_manifest.json` 共包含 **251 条**独立验证记录，完整覆盖 **4 种协议场景**（单图无参考、连拍、多视角、双目），"
        "用于在不接触测试集的前提下全面检验单图压缩、相关性判定与多参考融合。"
    )

    k1, k2, k3, k4 = st.columns(4)
    render_kpi(k1, "验证目标图总数", "251 张", "磁盘 png_pool/val 共 3,168 张", "#2563eb")
    render_kpi(k2, "单图无参考 (Single)", "100 张 (39.8%)", "Flickr2K · oracle_y = 0", "#f59e0b")
    render_kpi(k3, "多图有参考 (Multi)", "151 张 (60.2%)", "双目 100 + 多视角 30 + 连拍 21", "#16a34a")
    render_kpi(k4, "实体零泄漏状态", "0 碰撞", "与 train/test/ood 完全隔离", "#0284c7")

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    val_table = pd.DataFrame(
        [
            {
                "协议组 (protocol_group)": "P1_P2_single_retrieval",
                "来源数据集": "Flickr2K",
                "单图 / 多图": "单图 (Single)",
                "target_x 数量": 100,
                "占比": "39.8%",
                "oracle_y 帧数": "0",
                "磁盘 val 总图": 450,
                "场景特征与评估作用": "多样自然/人文单图，无同场景参考；用于评测单图压缩及零相关误触发率",
            },
            {
                "协议组 (protocol_group)": "P4_stereo",
                "来源数据集": "Cityscapes",
                "单图 / 多图": "多图 (Multi)",
                "target_x 数量": 100,
                "占比": "39.8%",
                "oracle_y 帧数": "1 (固定左/右目)",
                "磁盘 val 总图": 200,
                "场景特征与评估作用": "车载前视双目街景，中等水平视差；模拟车联网/道路监控双目协同场景",
            },
            {
                "协议组 (protocol_group)": "P3b_multiview",
                "来源数据集": "DTU MVS",
                "单图 / 多图": "多图 (Multi)",
                "target_x 数量": 30,
                "占比": "12.0%",
                "oracle_y 帧数": "3 (固定 3 视角)",
                "磁盘 val 总图": 2352,
                "场景特征与评估作用": "多视角/多光照物体拍摄，大视差与遮挡明显；检验强几何变化下的鲁棒性",
            },
            {
                "协议组 (protocol_group)": "P3a_burst",
                "来源数据集": "HDR+ Full",
                "单图 / 多图": "多图 (Multi)",
                "target_x 数量": 21,
                "占比": "8.4%",
                "oracle_y 帧数": "1 ~ 3 (均值 2.8)",
                "磁盘 val 总图": 166,
                "场景特征与评估作用": "手机手持连拍，微小抖动与曝光差异；代表极高相关性的云端历史帧场景",
            },
        ]
    )
    st.dataframe(val_table, use_container_width=True, hide_index=True)

    st.subheader("验证集四类场景真实示例图（target_x vs oracle_y）")
    filter_opt = st.radio(
        "筛选查看验证场景",
        ["全部 4 类场景", "仅看单图 (Flickr2K · 100 张)", "仅看多图 (HDR+ / DTU / Cityscapes · 151 张)"],
        horizontal=True,
    )
    for sample in showcase["val_samples"]:
        if filter_opt.startswith("仅看单图") and not sample["is_single"]:
            continue
        if filter_opt.startswith("仅看多图") and sample["is_single"]:
            continue
        render_sample_group(sample)


def tab_all_scenarios(showcase: dict) -> None:
    st.subheader("训练 / 域内测试 / OOD 跨库测试 / 1024 拼图全场景图库")
    section = st.radio(
        "选择数据集划分",
        options=[
            "训练集 Train (16,657)",
            "域内测试 Test (264)",
            "跨库 OOD 测试 (522)",
            "高分拼图 Tiling (40)",
        ],
        index=1,
        horizontal=True,
    )

    if section.startswith("训练集"):
        st.markdown(
            "训练集 `train_pool.jsonl` 包含 **6,075 个独立实体、16,657 张图像**："
            "其中 **2,944 个单图实体**（Flickr2K 2,144 + DIV2K 800）与 **3,131 个多图实体**（Cityscapes 2,975 双目对 + HDR+ 139 连拍组 + DTU 17 多视角扫描共 6,664 图）。"
        )
        for item in showcase["train_samples"]:
            st.markdown(
                f"**{item['label']}** &nbsp;|&nbsp; "
                f"<span style='font-size:0.84rem;color:#475569;'>实体 ID：`{item['entity_id']}` · 角色：`{item['role_group']}` · 该实体含 `{item['total_imgs_in_entity']}` 张图</span>",
                unsafe_allow_html=True,
            )
            cols = st.columns(max(3, len(item["imgs"])))
            for i, p in enumerate(item["imgs"]):
                cols[i].image(
                    load_image(p),
                    caption=f"实体帧 #{i + 1}",
                    use_container_width=True,
                )
            st.divider()

    elif section.startswith("域内测试"):
        st.markdown(
            "域内测试集 `test_manifest.json` 共 **264 张目标图 `target_x`**（磁盘 `png_pool/test_indomain` 总计 5,501 PNG）：\n"
            "- **单图 124 张（47.0%）**：DIV2K (100) + Kodak 经典基准 (24)；\n"
            "- **多图 140 张（53.0%）**：HDR+ Subset 连拍 (80, `oracle_y` 1~3) + DTU MVS 多视角 (60, `oracle_y` 3)。"
        )
        for sample in showcase["test_samples"]:
            render_sample_group(sample)

    elif section.startswith("跨库 OOD"):
        st.markdown(
            "跨库 OOD 测试集 `ood_manifest.json` 共 **522 张目标图 `target_x`**（**100% 为多图**，磁盘 `png_pool/test_ood` 总计 1,344 PNG）：\n"
            "- **KITTI Stereo 2015**（200 对，自动驾驶道路双目）\n"
            "- **Cityscapes OOD**（200 对，未见城市双目）\n"
            "- **ETH3D Test**（72 组，室内外大视差多视角，`oracle_y = 3`）\n"
            "- **InStereo2K**（50 对，室内近景高精双目）"
        )
        for sample in showcase["ood_samples"]:
            render_sample_group(sample)

    else:
        st.markdown(
            "高分辨率拼图压力测试 `tiling_manifest.json` 包含 **40 张 `1024×1024` 无损 PNG**（DIV2K Val 20 张 + ETH3D Test 20 张），"
            "专门验证大尺寸图像分块（Tiling）编解码时的接缝平滑度与显存占用。"
        )
        cols = st.columns(2)
        for i, item in enumerate(showcase["tiling_samples"]):
            cols[i % 2].image(
                load_image(item["img"]),
                caption=f"{item['source_dataset']} | {item['sample_id']} | 原始尺寸 {item['orig_hw']}",
                use_container_width=True,
            )


def tab_cloud_gallery(showcase: dict) -> None:
    st.subheader("模拟云库（Simulated Cloud Gallery）5 步构建流程")
    st.markdown(
        "在真实云端分布式图像压缩场景中，云端存有海量**既包含可能相关的历史/邻近照片，又混杂大量无关公共图像**的图片库。"
        "我们按以下 5 步严格构建了零泄漏、可复现的 **4,643 张模拟云库 + FAISS HNSW 检索索引**："
    )

    steps = [
        (
            "Step 1 · 双源图像池汇集（公开干扰池 + 非目标存量帧）",
            "将两类图像混合入库：一是 `open_public` 公共云端干扰候选（3,291 张），用于模拟真实云端大量无关照片的检索干扰；"
            "二是来自域内与 OOD 多图测试场景的 `non_target_stock_frame` 非目标存量参考帧（1,353 张，严禁包含任何 `target_x` 目标图本身）。",
        ),
        (
            "Step 2 · 双重近重复防泄漏清洗（DINOv2 Cosine > 0.92 & pHash ≤ 6）",
            "对全部 3,291 张公共候选图与测试目标图做两级近重复扫描：语义级采用 **DINOv2 余弦相似度（阈值 0.92）**，"
            "像素级采用 **感知哈希 pHash 汉明距离（阈值 ≤ 6）**。实测精准捕获并剔除 **1 对**跨集近重复"
            "（`flickr2k/002470.png` vs `flickr2k/002315.png`，DINOv2 余弦 `0.9248`），最终保留 **3,290 张**公共干扰图，合计 **4,643 张**入库。",
        ),
        (
            "Step 3 · 四重静态零泄漏审计（Entity / Path / MD5 / RGB SHA-256）",
            "执行全自动静态审计脚本验证：`train / val / test_indomain / test_ood` 四划分间实体 ID 碰撞为 **0**、MD5 碰撞为 **0**、"
            "RGB 像素 SHA-256 碰撞为 **0**；`gallery_manifest.json` 中目标图泄漏为 **0**、标签泄漏为 **0**；全库 29,960 张 PNG 完好率 **100%**。",
        ),
        (
            "Step 4 · DINOv2 768 维特征编码与 FAISS IndexHNSWFlat 建库",
            "对全部 4,643 张入库图提取 **768 维 DINOv2 视觉特征**，构建 **`faiss.IndexHNSWFlat`** 近邻检索索引"
            "（`ntotal = 4,643`, `d = 768`, `efConstruction = 200`, `efSearch = 64`, `max_level = 2`，索引文件 `indices/gallery_hnsw.faiss` 仅 `14.8 MiB`），"
            "支持毫秒级 Top-K 检索。",
        ),
        (
            "Step 5 · 端云解码检索闭环与零泄漏退化保护",
            "推理时端侧只发送 `< 0.1 bpp` 渐进码流 `B_r`；云端先解码出仅依赖码流的初始重建 `μ_X` 与不确定度 `σ_X`，"
            "用 `μ_X` 去 4,643 张模拟云库检索 Top-K 候选 `Y`，再由阶段 1B 双层相关性估计器 `ρ = (ρ_global, ρ_map)` 判定相关性："
            "对单图/干扰图（低 `ρ`）自动关闭参考路径，确保严格零泄漏退化；对连拍/双目/多视角（高 `ρ`）则注入云端边信息辅助 SD3.5 生成重建。",
        ),
    ]
    for title, desc in steps:
        st.markdown(
            f'<div class="step-card"><div class="step-title">{title}</div><p class="step-desc">{desc}</p></div>',
            unsafe_allow_html=True,
        )

    st.subheader("模拟云库 4,643 张入库图精确构成")
    c1, c2 = st.columns([1.2, 1])
    gal_df = pd.DataFrame(
        [
            {"来源类别": "公共云端干扰库 (open_public)", "子数据集": "gallery_public", "数量": 3290, "占比": "70.9%"},
            {"来源类别": "非目标存量帧 (stock_frame)", "子数据集": "test_indomain / hdrplus", "数量": 593, "占比": "12.8%"},
            {"来源类别": "非目标存量帧 (stock_frame)", "子数据集": "test_ood / cityscapes", "数量": 200, "占比": "4.3%"},
            {"来源类别": "非目标存量帧 (stock_frame)", "子数据集": "test_ood / kitti_stereo_2015", "数量": 200, "占比": "4.3%"},
            {"来源类别": "非目标存量帧 (stock_frame)", "子数据集": "test_indomain / dtu", "数量": 180, "占比": "3.9%"},
            {"来源类别": "非目标存量帧 (stock_frame)", "子数据集": "test_ood / eth3d", "数量": 130, "占比": "2.8%"},
            {"来源类别": "非目标存量帧 (stock_frame)", "子数据集": "test_ood / instereo2k", "数量": 50, "占比": "1.1%"},
        ]
    )
    with c1:
        st.dataframe(gal_df, use_container_width=True, hide_index=True)
    with c2:
        gal_chart = (
            alt.Chart(gal_df)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
            .encode(
                y=alt.Y("子数据集:N", sort="-x", title=None),
                x=alt.X("数量:Q", title="入库张数 (合计 4,643)"),
                color=alt.Color(
                    "来源类别:N",
                    scale=alt.Scale(
                        domain=["公共云端干扰库 (open_public)", "非目标存量帧 (stock_frame)"],
                        range=["#64748b", "#0284c7"],
                    ),
                    legend=alt.Legend(orient="bottom"),
                ),
                tooltip=["来源类别", "子数据集", "数量", "占比"],
            )
            .properties(height=275, title="云端 FAISS 库成分分布")
        )
        st.altair_chart(gal_chart, use_container_width=True)

    st.subheader("模拟云库真实入库图样（含 FAISS 索引编号）")
    cols = st.columns(3)
    for i, item in enumerate(showcase["gallery_samples"]):
        cols[i % 3].image(
            load_image(item["img"]),
            caption=f"{item['pool_label']} | {item['gallery_id']} (faiss_idx={item['faiss_idx']})",
            use_container_width=True,
        )


def tab_audit_and_gradient() -> None:
    st.subheader("1. 跨场景相关性梯度基准（Copy-Y1 Baseline）")
    st.markdown(
        "**Copy-Y1** 指“直接把最优配对参考图 $Y_1$ 当作目标图 $X$ 的重建结果”时的质量指标。"
        "该指标量化了不同场景中 $X$ 与 $Y$ 的**天然相关性强度**，证明本数据集覆盖了从**极强相关（32.5 dB）**到**大视差弱相关（9.2 dB）**再到**零相关（单图）**的完整谱系："
    )

    grad_df = pd.DataFrame(
        [
            {"场景数据集": "HDR+ Subset (连拍)", "样本数": 80, "Copy-Y1 PSNR (dB)": 32.54, "LPIPS (Alex) ↓": 0.0240, "DISTS ↓": 0.0166, "相关性等级": "极强相关 (微小手抖)"},
            {"场景数据集": "Cityscapes (车载双目)", "样本数": 200, "Copy-Y1 PSNR (dB)": 22.05, "LPIPS (Alex) ↓": 0.1398, "DISTS ↓": 0.0552, "相关性等级": "强相关 (规则水平视差)"},
            {"场景数据集": "InStereo2K (室内双目)", "样本数": 50, "Copy-Y1 PSNR (dB)": 15.97, "LPIPS (Alex) ↓": 0.3949, "DISTS ↓": 0.1096, "相关性等级": "中等相关 (近景大视差)"},
            {"场景数据集": "KITTI Stereo 2015 (道路双目)", "样本数": 200, "Copy-Y1 PSNR (dB)": 14.93, "LPIPS (Alex) ↓": 0.2739, "DISTS ↓": 0.0988, "相关性等级": "中等相关 (高速基线视差)"},
            {"场景数据集": "ETH3D Test (跨库多视角)", "样本数": 72, "Copy-Y1 PSNR (dB)": 13.72, "LPIPS (Alex) ↓": 0.5914, "DISTS ↓": 0.2578, "相关性等级": "弱相关 (跨视角几何变换)"},
            {"场景数据集": "DTU MVS (多视角物体)", "样本数": 60, "Copy-Y1 PSNR (dB)": 9.18, "LPIPS (Alex) ↓": 0.5840, "DISTS ↓": 0.2125, "相关性等级": "极弱像素对齐 (大视角+光照变化)"},
        ]
    )

    c1, c2 = st.columns([1.25, 1])
    with c1:
        st.dataframe(grad_df, use_container_width=True, hide_index=True)
    with c2:
        gchart = (
            alt.Chart(grad_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                y=alt.Y("场景数据集:N", sort="-x", title=None),
                x=alt.X("Copy-Y1 PSNR (dB):Q", title="Copy-Y1 PSNR (dB)"),
                color=alt.Color("Copy-Y1 PSNR (dB):Q", scale=alt.Scale(scheme="blues"), legend=None),
                tooltip=["场景数据集", "Copy-Y1 PSNR (dB)", "LPIPS (Alex) ↓", "相关性等级"],
            )
            .properties(height=265, title="六大多图场景天然相关性梯度")
        )
        st.altair_chart(gchart, use_container_width=True)

    st.subheader("2. 数据集四大强制审计断言（AUDITED_CLEAN）")
    audit_df = pd.DataFrame(
        [
            {"审计断言": "Assertion 1 · 零泄漏隔离", "核验内容": "train / val / test_indomain / test_ood 间 Entity ID、MD5、RGB SHA-256 碰撞均 = 0；云库目标/标签泄漏 = 0", "结果": "PASS"},
            {"审计断言": "Assertion 2 · 图像完整性", "核验内容": "全量扫描 29,960 张 PNG 文件解码完整性与 384×384 分辨率规范，坏图数 = 0", "结果": "PASS"},
            {"审计断言": "Assertion 3 · 双重近重复清洗", "核验内容": "DINOv2 Cosine > 0.92 + pHash ≤ 6 跨库去重，精准剔除 1 对近重复，残留碰撞 = 0", "结果": "PASS"},
            {"审计断言": "Assertion 4 · 相关性梯度有效性", "核验内容": "实测 Copy-Y1 严格满足 HDR+ (32.54 dB) > Cityscapes (22.05 dB) > ETH3D / DTU (13.72 / 9.18 dB)", "结果": "PASS"},
        ]
    )
    st.dataframe(audit_df, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Cloud-DIC 数据集与模拟云库汇报",
        page_icon="☁️",
        layout="wide",
    )
    inject_styles()

    st.markdown(
        """
        <div class="hero-box">
            <h1>☁️ Cloud-DIC 数据集全景与模拟云库构建汇报</h1>
            <p>
                面向分布式云端图像压缩（SD3.5 双层 ρ-耦合矫正流）的多场景基准数据集：
                全量 <b>29,960 张</b> 经零泄漏审计的无损 PNG，覆盖 <b>9 个公开数据集</b>、<b>单图 / 连拍 / 多视角 / 双目</b> 四大相关性场景，
                并配套 <b>4,643 张 DINOv2 + FAISS HNSW 模拟云端检索库</b>。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    render_kpi(k1, "全库审计 PNG", "29,960 张", "384×384 统一规范 · 坏图 0", "#2563eb")
    render_kpi(k2, "训练集 (Train)", "16,657 张", "6,075 实体 (2,944单 + 3,131多)", "#0284c7")
    render_kpi(k3, "验证集 (Val)", "251 目标图", "100 单图 + 151 多图 (盘共 3,168)", "#16a34a")
    render_kpi(k4, "测试集 (域内+OOD)", "786 目标图", "域内 264 + 跨库 OOD 522 (+40 拼图)", "#7c3aed")
    render_kpi(k5, "模拟云库 (FAISS)", "4,643 张", "3,290 公共干扰 + 1,353 存量帧", "#ea580c")

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    showcase = load_showcase()

    tabs = st.tabs(
        [
            "📊 全景总览与划分",
            "🎯 验证集 251 张深度拆解",
            "🖼️ 训练 / 测试全场景图库",
            "☁️ 模拟云库构建流程",
            "📈 相关性梯度与零泄漏审计",
        ]
    )
    with tabs[0]:
        tab_overview()
    with tabs[1]:
        tab_validation_251(showcase)
    with tabs[2]:
        tab_all_scenarios(showcase)
    with tabs[3]:
        tab_cloud_gallery(showcase)
    with tabs[4]:
        tab_audit_and_gradient()


if __name__ == "__main__":
    main()
