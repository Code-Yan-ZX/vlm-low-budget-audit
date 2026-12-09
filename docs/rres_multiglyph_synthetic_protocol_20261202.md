# 固定预算的多字形构造碰撞实验

在八张已接触的 HierText 照片上，按固定父图顺序分别构造两组 0／8、3／9、B／E 和 1／7。原图标签是合成的。所有样本均以预定的 15 像素字号和对比度 64 达成完整 247-token 低清入口逐位一致，补偿幅度最多 20 灰度级且只修改标签区。固定 PP-OCRv4 用共享原图字形裁框读对这八对标签。此前 Qwen 模型未读过这一批构造标签。 CPU 构造与验证（本地归档,未入库:`Qwen_vl/outputs/rres_patch_source/cpu_multiglyph_collision_20261202/verification.json`）

已知同一物理 ROI，低清和原图来源都生成 `224×224` RGB，实际 64 个接收 token。使用 `Transcribe the single character printed on the gray label. Return only that character.`，每图四个条件。Qwen2.5-VL-7B 原生 BF16、`top_k=1`、单次编码和 2,048 生成 token 上限。冻结 32 条实际请求，单张 A40 加载后最多 420 秒，全程不训练。同一低清输入逐步 logits、视觉特征、位置和输出严格重放。严格主评分只去首尾空白，保留大小写，另报告折叠大小写的敏感性。至少 6/8 原图父图双正确时通过字形扩展门槛。按四个预定字符对逐组报告。该实验检验不同构造字符的采样歧义，并不估计真实文本碰撞频率。 冻结裁框（本地归档,未入库:`Qwen_vl/outputs/rres_natural_roi/cpu_multiglyph_crops_20261202/manifest.json`）
