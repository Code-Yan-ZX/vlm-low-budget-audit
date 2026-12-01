# HAWK原版与EADP组件：三个完整benchmark

2026-11-18。用户最新明确要求“直接跑几个数据集的全量，实验包括复现HAWK，都记录性能参数”。本授权取代此前24/96题及1800/3600秒的小面板限制，仅适用于下述固定全量评估；不训练、不恢复旧队列、不扫参数或扩候选。此前所有源码、输出、失败、历史handoff和用户dirty保留。

## 范围与数据

新source `Qwen_vl/scripts/hawk_full/`，run `Qwen_vl/outputs/hawk_full/run_20261118/`。复用当前Git分支，不改旧frozen source；可变导航仅复制snapshot绑定。

TextVQA_VAL5000题、ChartQA_TEST2500题（human/augmented各1250）、RealWorldQA765题，共8265题。原TSV MD5与ms-vlmeval0.0.18官方清单一致，直接解码原图片字节，保留同图多问及真实2/3/4个MCQ选项、Chart数值list答案，不去重题或补虚假选项。原字节图/真实RGB父图数分别3166、1509、762。真实encoded/RGB SHA均与保留240父图交集0，不删除题来冒称全量。全部是公开benchmark，含已有探索暴露，不称新的确认集。

同一Qwen2.5-VL-7B-Instruct快照`cc594898137f460bfe9f0759e9844b3ce807cfb5`，BF16、SDPA、batch1。HAWK固定官方commit`3af20714738cb339f687fd9d110a39b257418104`及其局部patched Transformers4.52.0，28头发布权重、逐头L2、ceil保留数、作者V2/V3生成状态修订不变。本轮复现当前发布实现和Table3对应三域full/80%剪枝行，不等同原CVPR执行树、全论文或离线head消融复现。

严格采用作者native evaluator：min_pixels1280×28²、max_pixels16384×28²、max_new_tokens2048、use_custom_prompt=False；原0.0.18官方prompt AST、top_p=.001/top_k=1/temperature=.01/repetition_penalty1，checkpoint实际do_sample=True/EOS保持；每次同种子20261118。所有质量请求fresh预处理、vision及KV，不跨条件共享缓存，重复父图仍按题计费。提示和评分器哈希独立冻结。

## 固定七条件

1. **full**：作者keep1。
2. **hawk20**：作者原评分及Top-K，K=ceil(.2N)。
3. **hawk_entropy20**：在同一HAWK query span上，用原始视觉/文本embedding负余弦图，沿视觉轴softmax(T100)求每个query的熵，保留最低20%（至少1），按softmax(-H/.010001)加权。用该query权重替换HAWK逐头QK的文本均值，随后保持作者nan_to_num、逐头L2及静态head权重；FP32加权累加后转回原QK dtype。其余Top-K不变。不是每头熵变体，不扫温度。
4. **hawk_facility20**：HAWK原总分FP32 minmax至非负作为被覆盖需求权重；flat case固定全1。用sim(i,j)=(cos(v_i,v_j)+1)/2的原EADP精确greedy facility从全部N选同K，替换Top-K，不预筛候选。平移/重标定改变facility目标，明确作为方法定义，不冒称等价兼容修复。CPU已证明FP32变换可能把极近原分数合为新tie；仅当Top-K差异完全处于同一精确映射边界时记录诊断而不停止，非finite、真正顺序反转或错K仍停止。该规则在任何新GPU质量输出前确定，不按结果放宽。
5. **hawk_entropy_facility20**：仅合并上两项已定义改变，不引入其他融合/平滑/超参。
6. **eadp20**：调用原EADP核心helpers、alpha.5/beta2、原text-alone tokenizer规则及全局均值，K=ceil(.2N)，原native空间平滑。生成输入与其他条件相同；这是同底座同native预算的实现参考，不自动声称EADP原表数字复现。
7. **rres20**：按原H/W和同一smart_resize计算native N，将ceil(.2N)×28²作为min=max像素预算，不执行高清编码。实际grid N未必精确等于HAWK K，逐条报告。

主自然QA8265×7=57855条，不复用旧小面板回答。本轮不因中间结果改方法、数据范围、参数或指标。原版数字复现与组合增益分别判断。

## 门禁、测量和执行边界

先CPU/source检查与冻结，再GPU。CPU原生几何范围：TextN1280–16170，Chart1287–1856，Real1287–2750。真实最大Text source35389为4608×3456，native4116×3080，grid[1,220,294]。必须覆盖此实输入资源门禁，不从旧2255-token门禁外推。

门禁最多64次生成：同一weights上的旧冻结HAWK wrapper与新wrapper原版full/hawk首logits及生成IDs逐位身份；真实变体K、finite、重复选集/输出、全K身份、压缩prefix/mRoPE/cache/decode一致；固定1/16精确输出长度；最大实际N资源资格。未过对应门禁不得给正常质量结论。实现错误停止并保存，不静默降低分辨率、换backend或候选近似。

定时名册：每域按SHA256(question NUL parent)取前8不同父图，共24题；7条件×cap1/固定16×3重复，共1008个预定计时key，各条件最多1暖机。条件顺序按固定hash轮换。固定16不当自然回答时延。若资源污染，保留全部attempt，最多3次尝试同key，仍不合格则明确缺失，不按时延删结果。

每条自然QA也记录完整请求wall时间、首logits及首生成token时间、生成token数/EOS/截断、实际N/K、allocated/reserved peak，以及CUDA event的vision/scorer/entropy/similarity/facility阶段开销。额外记录完整pruning_total（含LN/QK）及原Top-K选择阶段；阶段区间可嵌套，不能盲目相加。主请求计时开图前至生成、文本decode及同步；模型加载、后置audit/hash/SQLite另列。测量hooks会有开销，条件间一致声明。显存含常驻模型；reserved反映allocator历史。A40不能直接对齐论文H20绝对速度；论文Table5为MME全套总时间，本轮不谎称复现该加速数。

SQLite独立新建，所有开始、失败、污染、重试落盘，主结果按唯一key保存；文件锁仅一个GPU owner，崩溃/重启不清空旧attempt，严格校验freeze后跳过已保存结果。总GPU生成attempt上限62000；首个post-load起全任务wall上限72小时，包含等待/恢复，不因重启重置。独立supervisor每5秒核对持久化deadline，仅对自己创建的worker进程组先TERM、最多10秒后KILL，以约15秒轮询/退出裕量处理不可中断的prefill或facility核；首次加载前另有7小时外层上限（含最多6小时资源等待）。最多一次瞬态资源重试/自然key；非资源算法错误不无限修复。已有允许卸载占用的qwen3:32b授权可用于Ollama自动重载；仅卸载该模型，不停服务、不杀其他任务。其他compute竞争则等待，累计有界；遥测/请求前后资源记录只支持采样资格，不能证明绝对连续隔离。自然QA若遇竞争仍保留有效质量但成本标记；OOM/超时/不完整不得静默删题或算正常EOS。

原版与变体若在native最大图资源资格未过，当前固定pipeline整体停止并登记资源资格失败，不把缩小图当原recipe成功。若未来决定仅继续其他已合格条件，须在新的执行版本事先写明其范围，不能在本pipeline静默删条件；完成表须显示缺项及失败分母。全部任务完成或达到停止边界后退出，不排下一GPU、训练或新候选。

## 评分与判断

Text十票留一共识；Chart忠实固定官方process_line(relaxed_accuracy)，包括预测/目标调用顺序，另报human/augmented；RealWorld官方本地exact matching选项/文本，不调用外部judge。gold仅CPU评分，不进入选择/生成。报告每域完整expected/observed、失败/空答/截断，partial不报完整成功。

原版full与hawk20对论文Table3分别核对，先解释full基线差异；组合报告对原HAWK及Full的配对修复/破坏，并保留EADP/Rres强参考。不能把指标差全解释成视觉机制，少量原图审查另列AI/单位/别名限制。训练free不等于离线校准零成本；本轮发布head权重估计未重做。

只有任务质量改善与全部新增开销一起成立，才有继续讨论价值。新组合即使有效也不自动构成原创贡献；若收益不稳定或被简单参考支配，如实停止，不追分调参或扩候选。
