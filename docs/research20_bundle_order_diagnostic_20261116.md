# 多问压缩的题目身份、顺序与选择：27条原生诊断

已完成27/27条新自然生成，0导入、0失败、0截断；三个原序native null全部通过。结论是**当前错误由题目身份、视觉选集和读取状态共同影响，不能只解释为中间题更难、越晚越遗忘或最后一道题选择偏置**。本实验没有提出新压缩方法，也没有取得效率或独立泛化证据。

这是[第三轮](research20_round3_results_20261116.md)之后的一项小鉴别，不改变原20结果、评分和角色；[完整20项表与资源](research20_round1_results_20261116.md)、修订20问题与阶段覆盖（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/role_qualification_overlay_v1/review.md`）仍保留。原20冻结队列完整；R21在机制门禁停止、没有运行预定216+36 QA；S1有限训练和真实QA初筛完成，当前没有可晋级的方法贡献。不能把诊断调用数补成原创方法数。

## 为什么需要这个新实验

复用原12页Doc bundle发现，full第1/2/3槽分数为97.77/100.00/95.83%，attention KV为94.07/63.36/93.10%。24个原始输出都完整，编号唯一、无截断；不能用统一解析失败解释。中槽低分本身仍混杂题目身份，且原方法用dense prefill后再压视觉KV，不是短输入prefill。

先冻结原manifest前3页`jyxf0227 / rtdv0228 / zhhd0227`，不按错误挑选；第三页原来两臂都全对。每页三问做012/120/201三个循环，每题恰好在每个槽出现一次。三臂F/R/Z分别为：

- F：当前题序full，原生1024视觉KV。
- R：当前题序dense prefill，按原最后8个prompt query重新选择每层、每KV-head的256视觉索引。
- Z：当前题序重新dense prefill，仅固定本次原序R的视觉索引；gather当前KV，保留全部当前text KV、logits、原生mRoPE及当前自然生成轨迹。

共3页×3题序×3臂=27条，全部新跑。原6条full/R只读作历史身份核对，不充新样本。九个题序各共享一次完整视觉编码，生成cap256和原编号ANLS解析保持不变。Z的索引来源是已付费的原序R，输入只含公开图像和问题；不是答案oracle，也不是免费cache。

原生prefill首token确实未受后置KV剪枝影响，但本次所有输出首token都是编号`1`，不是第一题事实答案。全部text KV也来自dense prefill。因此不能从首槽较好推断“整题受full保护”，也不能外推到输入token裁剪方法。

## 全部父图与问题轨迹

|父图|F均分%|R均分%|Z均分%|R−Z pp|
|---|---:|---:|---:|---:|
|jyxf0227|100.000|87.848|89.744|−1.895|
|rtdv0228|100.000|82.479|88.889|−6.410|
|zhhd0227|100.000|100.000|100.000|0.000|
|三父图等权|100.000|90.109|92.877|−2.768|

下面按原问题身份对齐槽位，不将不同题目的slot均值当因果证据。全部原始字符串、81个官方分数和完整九问题轨迹见全量报告（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/bundle_order_results_v1/final/report.md`）。

|原问题/父图|Z在slot1/2/3|R在slot1/2/3|范围内判断|
|---|---|---|---|
|创办人 /jyxf|三槽均正确Rodman|正确 /Osler /正确|R改变选集后在中槽造新人名错误；Z未出现。|
|秘书职称 /jyxf|三槽均`Honorary Secretary`，ANLS69.23|完整职称 /截短 /截短|Z错误跟题身份而非固定槽；R有修复，也有别题破坏。|
|会议地点 /rtdv|`Swanson` /`Swanson` /`Swanson Center`|完整 /截短 /完整|固定视觉索引仍可随顺序恢复，纯“缺了某个source行”解释不够。|
|报告人 /rtdv|三槽均`Mr. Bucholz`|正确 /`Mr. Chairman` /正确|R修复地点时同时损伤另一题。|
|会议日期 /rtdv|三槽均`April 8, 1982`|正确 /`April 3, 1982` /正确|后者仍获92.31 ANLS，但数字改变，不当事实正确。|
|另外四个问题|三槽均满分|三槽均满分|包含第三父图的三题；负控制未损伤。|

R−Z在全部27个相关事实格是2提升/3退化、−2.768pp；只看两个重排是2提升/3退化、−4.153pp。按ANLS≥.8离散阈值则2修复/2破坏，日期改错仍被阈值计正确，故连续分、原文和事实错误都保留。27事实格不是27独立父图；本实验只有3曝光父图，不作总体显著性声明。

原序R/Z三页的token、文本和选集都精确相同；九个相同prompt的R/Z在prefill logits SHA、完整输入IDs和原生positions上也一致。跨题序四流encoder SHA和每页prompt长度相同。Z逐层保留当前text KV的门禁通过；没有保存全部巨大KV供离线重建，不能额外宣称跨题序KV张量位级相同。

两种重排相对原序的R选集Jaccard均值约.8226，有17/1728相关layer/head格完全相同。该数只描述集合变化，不能证明重要视觉内容改变或把1728当独立样本。全部三个题序两两比较的2592行及各父图范围均保存，没有只选低Jaccard层。

## 一个更简单的竞争解释：probe实际来自模板

18个压缩调用×36层的648份probe记录，最后8 token始终是：

```text
 when possible.<|im_end|>
<|im_start|>assistant
```

它们不是最后一道题的字面文字；其隐藏状态已看到完整prompt，仍可能表达问题，不能直接判作bug或断言没有问题信息。当前题序改变了这些相同文本token的上下文，同时改变选择及其后的读取轨迹。

[SnapKV原文](https://arxiv.org/html/2404.14469v1) §3.2、§4.1和§4.2已研究prompt末端观测window、query投票和部分答案/池化问题。调整观测位置或数量不能仅凭QA修复成为新方法，也不能将其结果写成未复现的官方SnapKV成绩。这个近邻要求先有更强简单参考，防止以后候选只胜过某个弱配置。

下一项参考校准仅完成设计讨论，**用户已暂停研究，新runner尚未落盘、没有最终CPU门禁，新增调用为0**：同九prompt拟对比legacy subset-Q suffix8、原生q_norm suffix8、原生suffix12及每题末4个question-content query共12。legacy8/native8比较旧Q重算与原生数值路径；native8/native12比较probe数量；native12/每题末4比较观测位置与可见上下文。原生Q拟从现有q_norm输出只读捕获，避免额外重跑q_proj；legacy臂另保留，不能默认数值精确相等。问题span必须映射完整实际渲染prompt与真实IDs，每题至少4token、标点计token、编号和模板不计，禁止复制或padding补足。当前接手状态以[研究入口](RESEARCH_CURRENT.md)为准。

早题query在原生因果prefill时尚未见后题，suffix query已见全文；原rows及future mask必须保持。因此即使12-vs-12改善，也只能说明观测位置/上下文组合更有用，不能单独归因字面语义覆盖。该设计属于同一已有机制的参考修订，不新增方法名额；用户明确恢复研究后，待CPU门禁、公开span审计与独立审查通过才启动，排队不计完成。

## 实际执行、成本与复现

最终源`bundle_order_diagnostic.py` SHA `a2fc2de8…`、test `72843e80…`，commit `7f413ce8`。14项CPU门禁及独审后启动；旧CPU版本和两项恢复修复意见均保留。自然生成结果先以raw提交，再做冻结验证、评分和主row提交；孤儿native事件会拒绝自动重推，需显式CPU恢复。实际调用数从全部事件统计，不用计划27覆盖重试次数。跨attempt 300秒post-load软预算含验证/评分/IO，未知成本拒绝恢复；本次单attempt正常完成，远未达预算。

|项目|实测|
|---|---:|
|新自然QA /导入 /训练 /确认调用|27 /0 /0 /0|
|共享prepare /自然生成事件|9 /27|
|worker wall|89.535秒|
|其中load /post-load|24.037 /65.498秒|
|prepare /QA事件累计|3.429 /35.892秒|
|外层launcher|94.964秒|
|失败 /截断 /孤儿|0 /0 /0|

事件、load/post-load和launcher是嵌套层级，不相加。模型加载前CPU dryfreeze完整process wall未单独计时，记录为未知，不填0；CPU门禁及独立stdlib分析另有各自时钟。九次prepare包含预处理、视觉编码和query embedding；每条生成包含实际capture、选择、审计复制、prefill和自然decode。原序R建索引成本已计入共享来源；共享encoder的单条cached生成时间不是fresh E2E时间。同期有桌面图形活动，正式干净延迟样本为0。

所有父图都已曝光，原240保留身份与本次parent/byte/pixel身份无交集。仅核metadata和已登记记录，不以此声称全系统OS层绝无内容访问。原始输入、配置、27raw+committed预测、失败目录、683初始及1068 loaded源快照、硬件采样均保留；用户原有未提交工作未改。

原生产物（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/bundle_order_v1`）、完整系统分析（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/bundle_order_results_v1`）、独立原始结果审计（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_bundle_order_results_independent_v1/interpretation.md`）、另一份独立解释（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/bundle_order_interpretation_independent_v1/review.md`）、外层硬件及资源（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/coordination/bundle_order_monitored_20261116T111224Z`）。

截至本诊断，第三轮及后继合计141次新自然生成（114+27），136次优化更新不变。该计数不包括原20和更早后续，不能冒充独立图片数。当前没有候选被锁定为最终方法，确认集继续保留。
