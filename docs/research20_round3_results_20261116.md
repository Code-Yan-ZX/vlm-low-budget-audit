# Research20 第三轮：可学习载体、关系机会门禁与共享 gate 初筛

本轮实际新增 **114次自然生成、136次优化更新**，并完成36层固定状态校准。没有找到可晋级的原创方法或可靠精度—成本优势。原20项首轮均已完成，E09/E13仍保留为直接先例参考；另编号的R21/S1合理假设均做了有界初筛，不回写原成绩或把它们的负结果当作失去合理假设资格。当前决定是停止局部关系码B的直接训练和共享gate S1的扩训；保留正常sequence-CE载体、全部负结果和逐父图证据。

原20的八字段卡片、原论文链接、独立审查和原始完整结果分别见[protocol](research20_protocol.md)、[首轮报告](research20_round1_results_20261116.md)。[上一轮](research20_round2_diagnostics_20261116.md)没有覆盖或改写。本轮所有新增生成仍使用曝光探索父图；没有使用独立确认集。

## 已有证据如何改变判断

**可靠支持到的范围。** E08的首logit线性状态运输失败不能代替正常答案训练实验。本轮原生完整答案+EOS载体确实能降低FIT损失；共享gate的35个有效层都收到过非零梯度。另一方面，当前共享gate初始化在六父图的全部层平均上都输给不依赖锚点的简单对照，任务训练后也没有出现值得扩大的生成信号。B的像素交换表明某些图表压缩会回答错误系列，但没有定位到2×2局部关系码可以修复的信息损失。

**未排除的解释。** 8个FIT父图、4轮确定顺序、1seed的原生训练可能过拟合或扰动原能力。阳性对照也发生遗忘，不能将本轮结果写成所有经训练gate近似无效。图表错误仍有legend文字、颜色关联、数值定位和跨cell关系等解释；不能把数值能读出等同于绑定已被完全隔离。所有dev反复曝光，不能用小样本bootstrap恢复独立性。

**只应停止某个实现。** 停止的是固定连续8行锚点＋post-SiLU rank32差分、当前PCA/ridge初始化及4×32更新规格，以及当前局部有向关系码的直接训练投入。不会由此否定全部FFN压缩、学习式视觉表示或关系建模。

## 正常学习载体：FIT损失下降，方法成绩为零

实现四流、RMS尺度保留的rank16残差adapter，接固定K256空间均值，524,288参数。对一张旧Doc dev图`context_doc_4782`使用第一原答案别名的全部token和EOS，共7个target token。8次实际更新使sequence CE从 **.281975降至.006839（−97.57%）**，四流梯度都有效，冻结主模型不在optimizer内、没有主模型梯度，tensor版本不变；没有重算权重内容hash。

前后自然输出分别为`herdman electric co.`和`Herdman Electric Co.`，两者原评分均1。因此这是可学习载体门禁，不是QA提升或方法贡献。训练中损失曾升到4.92775；保留全部步，没有只展示首末或最佳步。独立验证父图为0。

该图现在在项目级别属于**答案训练曝光**。后面S1的六图dev也包含它；S1仅训练另外八个不重合FIT父图，且不复用这个adapter/checkpoint，但不能再称该dev图在整个项目中从未被训练。增量使用记录见本轮数据账本目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_data_usage_v1`）。

完整载体产物（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/generative_carrier_v1`）、独立审计（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_carrier_v1/results_independent/interpretation.md`）。早期CPU容量测试用rank4拟合rank7目标的错误门槛已记录并修正为可实现教师；不是用失败门禁否决研究机制。

## 独立查新与资格决定

|问题|原始论文与已读范围|实质差异或缺口|本轮角色|
|---|---|---|---|
|S1：因果锚点post-SiLU gate差分|[R-Sparse](https://arxiv.org/html/2504.19449v1) §3–4；[CAPA](https://arxiv.org/html/2602.00247v1) §3–4/AppA；[MWOP](https://arxiv.org/html/2610.01434v1) §3–5；[TANGO](https://arxiv.org/html/2608.22117v2) §2/AppI|gate/value分离、激活复用、低秩控制已知。仅检验局部因果锚点的post-gate条件差分是否比完整gate更易近似；不能声称首次。|条件性实验假设，已实测，当前不支持晋级；未确立原创方法|
|A/S2：窄视觉残差、宽文本流|[δ-Vision](https://arxiv.org/pdf/2609.34972) §3及AppH；[SliceGPT](https://arxiv.org/html/2401.15024v2) §3.1–3.4；[MoT](https://arxiv.org/html/2411.04996v2) §2.2|δ-Vision附录已有逐层PCA投影/重建并传播；折叠GEMM和基运输亦已有。只把二者组合部署，当前不足以构成方法贡献。|已知部署参考，0实现/0GPU；两个agent同轴提案合并，只计一个问题|
|B：聚合前有向局部关系码|[Relation Networks](https://arxiv.org/abs/1706.01427) §2 Eq1；[MetaCompress](https://arxiv.org/html/2603.21701v1) §5；[CF-VLM](https://arxiv.org/html/2506.17267v1) §2–3|pairwise、低秩双线性、反事实训练均已知。拟检验同源固定token聚合中方向交互是否有必要；本地机会尚未识别。|24-call像素门禁完成，未实现关系码、0训练，不取得替代资格|

完整八字段卡片、阅读范围、反证和保留意见：训练表示卡（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_training_space_v1/cards.md`）、S1卡与成本（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_systems_space_v1/proposal_cards.txt`）、独立资格审查（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_candidate_independent_v1/review.md`）。没有以“未搜到完全相同标题”证明创新。

## B像素配对机会门禁：24/24完成，停止直接训练

冻结三父图：Chart2382、Chart235、Doc30081。每图保留original与一次等尺寸像素矩形交换；两类问题为binding和perception；两臂为full1024与四流固定2×2 mean256，共 **3×2×2×2=24次自然生成**。这与旧i02最近anchor分组不同；新增信息是检验真实像素干预以及一个更简单的固定mean载体，不能当重复旧错误。

所有编辑无缩放、重绘或padding，区域外像素完全相同，逆交换恢复原图；boxes/问题/金标在QA前冻结，两位审阅者看过原图和变体。三个derived PNG沿用原父图，不能计六独立图片或十二独立问题父图。full12/12、mean6/12，无失败或截断。

|父图|full原/换×两问题|mean绑定原/换|mean感知原/换|实际能解释什么|
|---|---:|---:|---:|---|
|Chart2382|4/4|0/2|2/2|mean跟随错误黑系列的legend，交换后输出也跟着变；不是固定答案塌缩。但legend OCR/颜色关联尚未隔离，更未证明2×2局部边是问题位置。|
|Chart235|4/4|0/2|0/2|直接读数也失败，感知损伤足以竞争解释关系题错误。|
|Doc30081|4/4|2/2|2/2|当前简单mean已正确；旧nearest-anchor日期错误在这个载体上未复现，不能据旧例训练新关系码。|

决定是**停止当前B局部关系码的直接训练**，不是关系问题不存在。未执行的追加legend转录诊断仍为0call，原因是当前证据和资源优先级，并非缺少用户授权。完整原图、编辑、24条预测、资源、独立决定见门禁产物（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/binding_pair_gate_v1`）、独立逐图分析（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_binding_results_review_v1/review.md`）。

## S1采集与固定状态：全部36层完成，初始化信号为负

S1保留全部1024视觉位置及原生attention、mRoPE、三路DS、up/down投影；仅在prefill对每8连续视觉行使用首行因果锚点，近似非锚点行`g_i = SiLU(W_gate x_anchor) + B A (x_i−x_anchor)`。decode全走原生MLP。以rank32计算的算术机会只在gate投影；没有视觉编码、KV或decode节省的假设。

8个旧FIT input cache不加载答案teacher；6旧dev重新从像素处理。每父图36层各采64个固定非锚点行，保存native post-RMS x/xa、post-SiLU g/ga、up及原生输出，14父图全部完成，3,171,893,174 bytes。实际是8个无生成prefill和6条full自然生成；后六条token/文本/评分均与旧merger full精确一致。输入采集不改原形状GEMM，不把捕获hook当方法加速。

每层512 FIT行做FP64校准、FP32因子及误差评估；不是最优reduced-rank regression。local32基来自delta输入未中心化PCA，再ridge拟合post-gate差分；global32/412用输入PCA和原gate权重后SiLU。另有同映射最优固定gate-MSE偏置、postlinear＋bias以及native/anchor-only/exact残差阳性。全部9对照、36层、6dev都保留。

|固定状态对照|层0–34的平均FFN相对L2|范围说明|
|---|---:|---|
|anchor-only|.95575|无低秩修正|
|S1 local32|.81302|当前初始化|
|同S1映射＋FIT最优常数bias|.72987|bias最优只针对gate MSE，非value/Wdown加权最优|
|global SiLU rank32|.72908|相同低秩参数量|
|global SiLU rank412|.58962|相同gate GEMM算术量，参数更多|
|postlinear＋bias rank32 /412|.71438 /.62216|仅固定状态鉴别，未进入native QA|
|native FP32相对原BF16算术差|.002195|单列，不从近似误差中扣除|

S1胜anchor-only 206/210个相关父图×层格，却输同映射常数202/210、global412 208/210；**六个父图的层均值都输后两者**。这些格不是210独立样本，主单位仍6父图。第35层只作算子诊断，其视觉FFN无法通过后续层影响答案；后面全部训练/QA臂都将第35层保持原生，避免把无效参数或剪掉dead work充作候选收益。

v1两层probe完成后，全层resume因int-key/JSON-string规范化差异失败，0新增层；v2仅修恢复身份规范化。两层重复用于验证恢复软件身份，因子hash、全部六父图×九对照和校准metadata精确一致，不作为新科学样本。全部CPU worker **352.762秒**，含v1失败5.719秒和重复probe。没有覆盖旧源、失败或旧因子。

原生采集（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/shared_gate_collection_v1`）、全36层校准（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/shared_gate_fixedstate_v2`）、全控制/跨父图解释（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_systems_space_v1/fixedstate_interpretation_v1.txt`）、独立复算（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_candidate_independent_v1/shared_gate_fixedstate_results_review.json`）。2.329GB因子档案包括全部九控制，不是单方法驻留内存。

## S1正常任务训练与自由生成：128更新、82/82 QA完成

有限CE试验在全层负初始化结果前已实现和审查；它是排除“仅校准失败”的有界任务学习鉴别，不是正信号晋级。四臂共享8 FIT父图、完整答案+EOS、确定循环4轮、AdamW lr3e−4、weight decay0、clip1、seed20261116。全部35层外部因子FP32训练，主模型冻结；主要QA因子BF16，S1另加FP32量化诊断。原生非重入checkpoint及zero dropout，全部冻结参数tensor版本不变。

|训练臂|参数|FIT初始/末平均CE|CE相对下降|优化秒|
|---|---:|---:|---:|---:|
|S1 local32|18,350,080|1.69470 /.23228|86.29%|28.379|
|global32|18,350,080|1.75125 /.28760|83.58%|26.925|
|global412|236,257,280|.53596 /.24898|53.54%|32.196|
|exact gate＋同rank32残差阳性|18,350,080|.35293 /.22960|34.95%|30.096|

6探索父图×11臂=66自然生成，另8 FIT×full/阳性=16条，共82，无缺失、重复、失败或截断，全部自然EOS。下表分数按三域各两父图等权；时间只是本次**桌面图形竞争下、固定臂顺序、自然输出长度的warm-model请求成本**，不是正式速度比较，不报告加速倍率。完整请求含新像素、预处理、视觉编码、layout、所有投影、prefill和decode到generation-ready；主模型/因子已驻留。预处理/视觉/layout本次未分别计时，加载、因子构建和checkpoint IO在worker wall另记。FIT QA复用输入cache，不混入E2E表。

|臂|视觉token|探索分数%|相对full增分/降分父图|请求均值ms|prefill /decode ms|
|---|---:|---:|---:|---:|---:|
|full|1024|100.000|0/0|673.0|248.5 /150.3|
|dense768|576|100.000|0/0|443.1|144.8 /149.9|
|R-res|256|100.000|0/0|320.1|90.7 /145.5|
|anchor-only|1024|30.000|0/5|595.2|226.1 /119.8|
|whole-FFN reuse|1024|30.000|0/5|521.1|145.1 /125.8|
|split-native-shape|1024|100.000|0/0|663.0|258.9 /147.4|
|S1 local32 BF16|1024|29.167|0/5|624.4|245.0 /133.4|
|global32|1024|59.524|0/4|676.5|228.2 /216.4|
|global412|1024|33.333|0/4|598.8|233.4 /133.3|
|exact gate＋rank32残差阳性|1024|0.000|0/6|626.0|265.0 /126.9|
|S1 local32 FP32|1024|29.167|0/5|645.4|258.8 /147.3|

S1相对global32无修复、破坏3图；相对global412各修复/破坏1图。Doc4782中S1为`herman electric`、global32为`Herdband Electric Co.`，两者都非正确字符串；Info68280为`50%`与`15%`，后者虽获2/3 ANLS仍非真值11%；Text3960中global32回答`Vikram Seth`，S1变为`vikram sharma`。Info68464的57%是S1唯一满分图。不能把字符串部分分看作数值事实正确。

BF16与FP32的S1均分相同，但Text4417输出从`baby fiction`变成`HarperCollins`，均错。因此没有证据表明因子量化是本次主因，也不能声称量化逐token无影响。split-native-shape六图全部正确，反对仅由gate GEMM分形状导致本次整体失败；它不是所有数值/实现错误的完整排除。

**阳性对照没有通过自然生成保真/泛化门禁。** FIT平均分由full .875降至.84375，0修复/1破坏；`50+→500+`为该破坏。`Red`仍未学出金标`Red and white`，末CE第二token NLL仍3.41065；Info66841的`+` NLL仍2.93290，故平均CE下降不表示每target已学会。六dev全部破坏，但输出均正常结束。首步在已正确Doc上的loss仅.001855，而下一父图原初始CE为.001201、在这一次其他图更新后变为1.649185，显示明显跨父图干扰；激进优化/过拟合是竞争解释。当前没有定位到gold shift、scope或native接口实现错误；训练不足和teacher-forcing与生成差异也未排除。这个阳性对照不支持对整个可训练gate机制下否定结论。

14对比全部作了事后探索性不确定性分析，**此family是在看到结果后定义，非预注册，且不覆盖此前20候选及自适应搜索**：三域内按父图配对，每域两图的4种有序重采样组成64个等概率组合；共同最大中心偏差95%半径33.33pp。S1−full为−70.83pp，联合带[−100,−37.50]；S1−global32为−30.36pp，联合带[−63.69,+2.98]；S1−global412为−4.17pp，[−37.50,+29.17]。此处联合带只反映六张曝光图的经验重采样，不承诺总体覆盖；同分臂的退化零宽percentile区间尤其不能解释为性能相等已获证实。不因这些带挑最好层或追加确认数据。

决定：**停止当前S1原型扩训练/样本/seed，不进入确认集或正式竞速。** 理由是固定状态的锚点优势不成立、当前任务训练无自由生成优势、阳性泛化也未建立，真实请求没有足以抵偿质量损失的信号。若未来重开，须先有新的表示/学习证据和稳定阳性，不是继续扫lr/rank/层数。CAPA/MWOP、random grouping、native postlinear-bias和安静成本仍未完成，但当前负信号不支持先支付这些竞争力实验。

全部82原始预测及训练（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/followups/shared_gate_native_v1`）、独立源码/逐条评分/资源审计（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_shared_gate_training_results_v1/audit.json`）、全部逐父图差分、阶段成本及14个区间（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/round3_shared_gate_summary_v1/summary.md`）。

## 全20方向结果与当前资源决定

下表复列不可变原20工作点，新增后续不回写旧成绩。主域为三域48曝光父图；Δ是原冻结机制对照，成本比是原固定16/R-res。它们与本轮六图panel不是同样本，不能跨表比较百分点或画成同一已确认Pareto前沿。所有seed、分域、区间、逐样本修复/破坏和每方向实际资源仍在[首轮完整表及资源链接](research20_round1_results_20261116.md)。原20共12614计划记录、12134新调用；20/20已完成，**已成立原创方法为0**。

|方向及核心机制|原分数%|原Δ对照pp|原固定16/R-res|截至本轮的证据及决定|
|---|---:|---:|---:|---|
|E01 像素packing/源位置|48.58|−4.05|1.095|输入上下文/位置混杂，远低简单降尺度；停止当前原型扩大。|
|E02 主V/DS独立assignment|69.89|+.12|1.204|少数修复、细空间更强；round2换投影次序无收益，未证明学习式全部无效。|
|E03 两代表rank-one变化|66.04|+17.60|1.425|后续192QA与PC/空间半分未支持当前构造的独特rank-one收益，残差幅度仍混杂；停止当前构造。|
|E04 ViT FFN插值|57.39|+4.77|1.428|原型视觉段更慢，质量损失大；不扩大训练/层搜索。|
|E05 跨流量化反馈|87.50|0|1.421|保留全1024token，反馈无独特支持；仅bytes参考。|
|E06 图边界代表|59.70|+.66|1.212|结构解释未隔离；B像素门禁未定位局部关系机会，不按该例继续加关系模块。|
|E07 assignment公共方向消除|64.82|−4.94|1.205|raw度量更好；停止该版。|
|E08 末text状态运输|70.89|+.41|1.210|三seed真实VAL泛化不足；本轮新sequence-CE载体可拟合，但未救原方法，不能泛称训练方向失败。|
|E09 自适应空间细分|69.90|+.26|1.286|SpecFlow直接覆盖，原参考角色保留；S1另编号有限初筛。|
|E10 视觉保Q压KV|33.54|−15.04|1.379|质量低且几乎不省总成本；停止当前路径，不能以原生移植申创新。|
|E11 signed集合误差|85.42|0|4.783|greedy选择约2.72s，未提供稳定QA收益；停止扩大。|
|E12 key方差校正|51.03|−19.81|1.723|校正有害，MomentKV覆盖交叉矩修订；不以该修订补独立方向。|
|E13 全支持重要性采样|84.82|+6.62|1.571|已有IS/ratio框架直接覆盖，原参考角色保留；R21另编号机制门禁后停，下游面板未执行。|
|E14 deRoPE选择|83.92|+.41|2.400|弱收益不足抵选择开销；停止当前选择器扩大。|
|E15 冻结视觉state|18.37|+1.88|1.204|后续FP32定位部分数值差仍未修QA；S1是另问题，不能拿它回填本臂成功。|
|E16 遍历×压缩因果|70.51|−.44|1.194|任务交互和分布混杂；round2 count-only无效，prefix内容近似原型又成本过高，停止旧实现。|
|E17 精确整集TopK复用|85.42|0|3.235|额外20448 eligible head-step真集合全变，停止整集exact reuse；非全部近似复用否证。|
|E18 永久退休visual KV|85.42|0|1.421|长QA破坏、低mass不保证已吸收；停止阈值扩规模。|
|E19 同页多问prefix缓存|85.42|0|1.425|同缓存机会full更好；工作负载参考，非原创。|
|E20 dense视觉KV嫁接|76.65|+5.70|1.514|后续来源/容量factorial已完成，付费dense信息只作因果诊断；非高效成绩。|

20候选不是20项独立创新。A已降参考，B门禁不够；R21/S1作为合理独立假设完成了各自预设的最小初筛，但当前停止扩展，尚无可晋级形成实质方法贡献的替代方案。修订问题名单为E01–E08、E10–E12、E14–E20、R21、S1；独立角色补充（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/audits/role_qualification_overlay_v1/review.md`）明确问题资格、阶段覆盖和方法贡献是三个不同判断。R21原计划的216+36 QA从未执行，其最小算子/原生pilot初筛不等于完整下游验证；不能把新编号的结果追溯填进E09/E13成绩或宣称论文目标达成。下一轮问题须来自现有证据与新的可区分机制，不再围绕gate或原模块无依据堆组件。

## 本轮资源、版本与复现边界

|实际工作|实际完成|worker wall秒|主要分项与限制|
|---|---|---:|---|
|sequence-CE载体|8更新、2自然生成|30.501|load23.390、训练2.700、prep .700；0独立验证|
|S1原生采集|14父图×36层；8prefill-only、6生成|60.293|load22.155、父图工作9.510、序列化/hash25.373；0近似方法QA|
|S1固定状态v1/v2|36层×9对照；含失败/重复|352.762|2CPU线程、0GPU；档案2.329GB包括全部对照|
|B像素门禁|24自然生成|49.988|load22.448、请求17.040；0关系码训练|
|S1原生任务训练/QA|128更新、64 CE面板forward、82生成|376.217|283events共204.361秒：load22.514、FIT cache .764、CE17.755、update117.595、QA45.734；另含因子加载、checkpoint、冻结及IO|
|S1事后配对汇总|66旧预测、14对比、64重采样|.022|stdlib、0新模型；独审与其他CPU测试另有记录|

四个加载GPU模型的worker进程wall合计约**516.999秒**，对应外层launcher合计531.695秒；后者包含监控且与worker嵌套，不能两者相加。CPU校准与部分GPU工作重叠，也不能把worker和CPU秒相加称本轮经过时间或GPU核秒。全部训练为136次更新（8+128），自然生成114次（2+6+24+82）；8个采集prefill和65个独立CE评估forward（载体末评估1＋S1面板64）另列，不能冒充QA。已计失败与重跑，不用未知wall填0。

只有root启动GPU，同期只读采样未干扰其他人的任务；桌面图形活动约30–40%，故本轮正式干净延迟测量为0。S1 local32训练峰值allocated约18.68GB，global412约22.73GB，均含已加载模型，不是增量模型内存或效率指标。EADP/旧学生/公开适配参考在原20保留；本轮没有以六图负筛选重新跑全部竞争力基线，也没有把旧公开机制适配称官方recipe复现。

代码固定在分支`codex/research20-open-space`，主要执行commit为`e7728c82`、`3bc6e6e4`、`598153e6`和`1b50ad89`，每次另有initial/loaded freeze及源snapshot。S1训练源SHA为`1d205e67…`，最终CPU门禁6项及独审后启动；核心算子15项、native scope5项、采集4项、固定状态math9项/v2 runner7项、binding13项、载体5项最终门禁各自记录，不将重复测试算新实验。旧失败/源码未覆盖；用户原有handoff及未提交目录保持原状。

原始运行、硬件采样、命令、外层资源：协调目录（本地归档,未入库:`Qwen_vl/outputs/research20/run_20261116/coordination`）。本轮的审查、数据账本和分析都只解释已完成计算，未把排队、计划或CPU身份通过当方法成功。
