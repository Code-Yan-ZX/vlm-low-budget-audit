# 固定视觉输入的语言侧数字来源实验

Qwen3 在原 80／86-token 财报低预算布局中，单独询问未编辑裁图仍在 48/48 个条件答出另一图刚补清的数字。真实视觉塔按原有图序复放的 24 组中，未编辑裁图和整页表示在四路 merger 前后逐位一致。实验检验语言模型是通过已经混入竞争信息的前缀位置读出，还是从答复位置直接读取竞争图 token。 单位置答复与真实视觉复放（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_tatdqa_vision_and_single_slot_link_20261203/report.json`）

保留完整的 12 页、两处数值、两个裁图顺序和原单位置提示，登记 768 条问答和四次重放。视觉权重、源图、序列和位置编码保持原路径。固定所有语言层的 SDPA。以原生路径和显式因果掩码不删除边为计算对照，分别阻断预填充最后一个位置之前的查询访问竞争裁图，阻断产生首个答案 token 及其后查询访问竞争裁图，同时阻断两个阶段，在整页取同等数量的视觉 key 作位置对照。位置对照删除同一查询行中的同等数量注意力边。最后一个预填充查询直接产生首答案 token，归入答案读取。预填充保护竞争裁图自己对本图的访问。阻断仅作用于语言层的注意力，不替换视觉输出和其他 token。低清与打乱都重放稠密对照和两阶段的四种组合。询问编辑图时重放稠密对照和对另一张裁图的联合阻断，核验可读的目标数字仍可输出。

按每页、所编辑数字和原／逆图序配对。主要终点是询问未编辑位置时，输出是否仍精确等于另一图中补清的数值。对每臂同时报告正确位置、其他数值、无法解析及达到固定生成上限。所有两阶段都阻断时，对真实、低清和打乱三臂直接比较首 token logits 哈希和生成 token。如果一致，说明编辑差异在允许的这些注意力路径被切断。单臂输出变化结合真图与打乱、空掩码、同 token 数对照解释，保留全部父页与可判定分母。整页对照不能保证数值语义等价，单列解释。阻断竞争源后尚未读出目标，只记错误抑制。

Tian 等用图间 attention 修改位置偏差，FOCUS 用多次加噪推理处理多图内容混入。Salazar 等已在视觉任务中区分直接和经文本中继的读取，Osaka 等已在生成过程中阻断对图的直接访问。这次将这些区分用于固定真实整页和未编辑裁图表示时，由局部原数字补清诱发的具体错误。结果来自已接触财报和冻结模型。 [位置偏差](https://openaccess.thecvf.com/content/CVPR2025/html/Tian_Identifying_and_Mitigating_Position_Bias_of_Multi-Image_Vision-Language_Models_CVPR_2025_paper.html) · [FOCUS](https://aclanthology.org/2026.aacl-short.42/) · [读取路径](https://arxiv.org/abs/2607.03358) · [生成期直接访问](https://arxiv.org/abs/2607.12815)

768 条问答和四次重放全部完成。86 token 的 44 个配对中，以真补清在未编辑位置产生的精准竞争答复计，原生、显式因果、阻断前缀、阻断答案读取、联合阻断和非竞争整页位置对照分别为 44、44、42、2、0、44。只阻断答案读取的降幅为 95.45 pp，11 张父页配对 95% 区间为 86.36–100.00 pp。阻断前缀单独降低 4.55 pp，区间为 0–11.36 pp。联合阻断后，所有 48 组的三臂首步 logits 哈希和完整生成 token 一致。86-token 组仅一个目标重新答对。询问编辑图的正对照在联合阻断另一图后仍为 44/44。这里的答案读取包含预测首答案 token 的最后一个预填充查询以及后续解码查询。原生与显式因果生成一致、首步 logits 哈希不同，主要阶段对比在显式路径内完成。 逐请求报告（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/tatdqa_language_source_intervention_qwen3_20261203/analysis/report.json`） · 独立分层结果（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_tatdqa_language_source_phase_score_20261203/report.json`） · 整页等边数对照的几何（本地归档,未入库:`Qwen_vl/outputs/rres_roi_readout/cpu_tatdqa_language_context_control_geometry_20261203/report.json`）
