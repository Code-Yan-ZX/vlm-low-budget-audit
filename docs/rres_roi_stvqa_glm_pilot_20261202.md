# GLM-4.1V 的源采样复验预检

冻结 Qwen2.5-VL 在独立 ST-VQA 上显示大尺寸原图相对同位置半采样 +12.67 ANLS 点。本轮用独立的 GLM 视觉编码器和文本模型复验同一物理对照的实际接口，在同一已曝光面板上做小规模架构转移。4 张图已在 Qwen 正式结果出现前以固定哈希选定，原生字高 `0,6)` 和 `[24,64)` 各 2 张。GLM 处理器先精确重放全部 8 种输入，本轮运行实际低清、原图和半采样的大尺寸条件，共 12 次开放问答。 [Qwen 正式报告（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/stvqa_receiver_confirm_20261202/analysis/report.md`） · GLM CPU 输入复核（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_stvqa_receiver_glm_feasibility_20261202/report_cu126_environment.json`）

三臂共用同一原题、上下文、词框、局部 112 画布与 16 token，实际视觉网格和 Qwen 物理预检一致。GLM 保留本地官方版本的原生推理和采样，同一父图各臂使用同一个冻结随机种子。预检最多生成 1,024 个总 token 以核验生成、截止和答案提取。逐请求保存总 token、可见答案 token、终止、截断、视觉编码调用和模型原始输出，若缺少最终答案则按空答案给分。报告 ANLS 和字面匹配及逐图方向，样本用于接口与架构初步检查。总时延和同模型定长输出使用不同生成口径。单张 A40，模型加载后最多 1,200 秒，无训练。 [GLM 模型与推理说明](https://huggingface.co/zai-org/GLM-4.1V-9B-Thinking#quick-inference)
