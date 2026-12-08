# Cloud-DIC Dataset & Simulated Cloud Gallery Showcase

本仓库为 **Cloud-DIC（分布式云端图像压缩）数据集与模拟云库构建汇报 Demo**，基于 Streamlit 构建并直接部署于 Streamlit Community Cloud。

## 核心内容
- **全景统计**：29,960 张经静态审计的 `384×384` PNG 图像，覆盖 9 个公开数据集（单图 / 连拍 / 多视角 / 双目）。
- **验证集 251 张精确拆解**：100 张单图（Flickr2K）+ 151 张多图（Cityscapes 100 + DTU 30 + HDR+ 21），附真实 `target_x` 与 `oracle_y` 对比示例。
- **训练 / 域内测试 / OOD 跨库测试 / 1024 拼图测试**全场景真实图库。
- **模拟云库构建流程**：3,290 公共云端干扰图 + 1,353 非目标存量参考帧 = 4,643 张入库图，DINOv2 (`>0.92`) + pHash (`≤6`) 双重近重复防泄漏清洗，`FAISS IndexHNSWFlat (d=768)` 建库与四重零泄漏审计。
- **Copy-Y1 相关性梯度基准**：从 HDR+ (`32.54 dB`) 到 DTU (`9.18 dB`) 的连续相关性谱系。

## 部署方式
- 在 Streamlit Community Cloud 中将主文件设置为 `streamlit_cloud_app.py`（本地运行可执行 `streamlit run streamlit_app.py`）。
- 所有示例图片（50 张压缩 WebP，总计 1.1 MB）已随仓库打包于 `demo_assets/`，冷启动秒开，无需下载外部大模型。
