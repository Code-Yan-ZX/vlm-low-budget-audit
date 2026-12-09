# ScreenSpot-Pro 分辨率相变曲线(1K → 4K)— 预注册(2026-12-09)

## 问题

在 4K 级 GUI 屏幕上,把整图分辨率从 256 到 4096 视觉 token 逐级扫描,对比两条
供给路径的**端到端壁钟成本—准确率**帕累托曲线,定位"整图升清"与"低清全局 +
Known-ROI 局部补清"的交叉拐点:

- `whole@K`:整图单一请求,请求面积 min=max=K×1024 px(Qwen3-VL factor 32),
  K ∈ {256, 512, 1024, 2048, 4096};
- `roi@K`:同一请求内两张图——整图按 256 token 预算、Known-ROI 源图裁块按
  K−256 token 预算(实际以处理器网格量化为准),K ∈ {512, 1024, 2048, 4096}。
  ROI 来自发布标注框(oracle 定位,登记为已知位置上限层,不是自动化主张)。

## 数据与名册

- `likaixin/ScreenSpot-Pro`,冻结修订 `210e78d3844251110bff86c95835ebd37a6930fa`,
  本地缓存 `/media/disk2/YZX/LMUData/ScreenSpot-Pro`(annotations + images)。
- 全部满足条件的任务(bbox 在图内、指令非空、图像可解码)进入名册,按稳定哈希
  排序取前 600 任务;应用与平台构成随冻结清单公布。每题一个指令,同一截图的
  多任务按父截图聚类计入区间。

## 任务接口与计分

- 提示词固定;`whole@K` 要求以"图内像素坐标 x y"回答目标中心;`roi@K` 指明第二张
  图为放大裁块,要求在第二张图内给出坐标,评测按两种解释(裁块坐标映射回整图 /
  直接整图坐标)取先命中的确定映射,规则冻结且对两臂对称(映射歧义只可能利于
  错误答案被救回的情况,登记为评测上限)。命中判分:映射回原图坐标落入
  作者 bbox。解析失败计零,保留在分母。
- 底座与实验 1 相同:Qwen3-VL-8B-Instruct 快照 `0c351dd…`,transformers 4.57.6,
  单卡 A40,BF16/SDPA,batch 1,贪心解码,max_new_tokens 64。整图与多图均为
  官方 stock 前向(DeepStack/mRoPE 由原生实现负责)。

## 计时口径

端到端壁钟/请求:含开图、resize、processor、视觉编码、prefill、生成、解码。
每臂每任务 1 次自然短答;以任务中位数聚合、父截图 bootstrap(10,000 次,
seed 20261209)给 95% 区间。资源竞争采样同实验 1。

## 门禁与停止

- 身份门禁(8 任务):重放逐 token 一致;roi 臂第二图实际 token ≥64;坐标解析
  管线在构造用例上精确命中。
- 预算单调性:同一 K 下 roi 实际总 token ≤ whole 实际 token 的 +15% 容差带
  (记录实际值为准);任何倒序或超容差即停并登记修正案。
- 输出:`Qwen_vl/outputs/screenspot_phase/run_20261209/`;汇总写入
  `results/canonical_tables/screenspot_resolution_phase.{json,csv}`;
  拐点由两条曲线的实测交点给出,不做外推。
- 本实验在实验 1 之后串行执行(同一 A40,避免计时污染)。
