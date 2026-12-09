# HAWK、EADP组件与R-res：三个完整数据集结果

2026-11-20。原HAWK七条件任务于北京时间09:30:31完成，supervisor/worker正常退出；47门禁、57,855自然QA、1,008正式计时及7暖机齐全。此报告讨论已经完成的七条件实验；11月19日另行授权的R-res训练修复实验仍在运行，不能把训练验证损失当作其全量准确率。

## 证据与复核

- [执行协议](hawk_full_prereg_20261118.md)；原始run（本地归档,未入库:`Qwen_vl/outputs/hawk_full/run_20261118`），原始DB为`results.sqlite3`。
- [固定完成版主报告](../Qwen_vl/outputs/hawk_full/run_20261118/analysis_20261120T013128_539811Z_2621759/report.json)，该版源SHA为`c399a5dd31623dab26cfa721cb0f57ebd465c1d45e902b2ca170720c877f6b7f`，完整性分析0异常。
- [独立CPU逐题重评及区间](../Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/core_ablation/quality_audit.md)：只读SQL，57,855条输出从原生private targets重新评分，与主报告逐条及21组汇总0差异。Chart子集复核（本地归档,未入库:`Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/core_ablation/chart_split_paired.json`）。
- 95%区间为10,000次父图配对percentile bootstrap，seed20261120；每次复制被抽父图的全部原题，按总分差/总题数计算，保留原question-weighted口径，未作多重比较校正。不是独立确认实验。
- [独立计时与尾部复核](../Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/timing_audit/timing_audit.md)。全部正式计时完整且资源采样合格；自然QA中的1条Chart facility请求标记资源竞争，保留其质量但不赋予干净成本资格。

同一Qwen2.5-VL-7B-Instruct、BF16/SDPA/batch1，作者原生高分辨率设置。HAWK为固定的当前官方发布版，不等同原CVPR实验二进制或重新做过离线头消融。EADP为同底座原核心实现参考，不是其论文完整recipe数字复现。本表不是Qwen3-VL实验，不能用Qwen3 DeepStack开关解释这些差异。

## 完整质量

各列为相应原生指标的百分数。TextVQA为十票留一共识得分，ChartQA为固定官方relaxed accuracy，RealWorldQA为本地官方匹配；不跨任务计算宏平均。

| 条件 | TextVQA VAL，5000题 | ChartQA TEST，2500题 | RealWorldQA，765题 |
| --- | ---: | ---: | ---: |
| Full | 85.336 | 86.760 | 68.889 |
| HAWK20 | 83.200 | 77.160 | 65.229 |
| HAWK20＋熵 | 83.358 | 76.960 | 64.967 |
| HAWK20＋facility | 81.766 | 74.960 | 65.359 |
| HAWK20＋熵＋facility | 81.646 | 74.520 | 64.444 |
| EADP20，同底座实现参考 | 71.824 | 65.120 | 61.307 |
| R-res20 | 77.260 | 83.160 | 64.837 |

全部接受QA无错误或空答；EADP在TextVQA有2条2048-token截断，仍保留在分母，其余条件无截断。Real的正确数依次为527、499、497、500、493、469、496。

| 相对HAWK的分数差，百分点 | TextVQA | ChartQA | RealWorldQA |
| --- | ---: | ---: | ---: |
| 熵 | +0.158，[-0.223,+0.536] | -0.200，[-1.003,+0.630] | -0.261，[-1.571,+1.047] |
| facility | -1.434，[-2.132,-0.748] | -2.200，[-3.788,-0.635] | +0.131，[-2.356,+2.618] |
| 熵＋facility | -1.554，[-2.240,-0.855] | -2.640，[-4.183,-1.095] | -0.784，[-3.268,+1.702] |
| R-res | -5.940，[-6.948,-4.966] | +6.000，[+4.525,+7.485] | -0.392，[-3.277,+2.484] |

方括号为上述描述性95%配对区间。它们支持Text/Chart上facility退化，以及R-res与HAWK之间相反的任务取舍；不支持把Real的3题差当作已证明非劣，也不能把熵的跨零区间解释为效果严格等于零。

ChartQA的R-res优势主要来自human子集：Full78.40、HAWK63.44、R-res74.48，R-res对HAWK **+11.04pp**，区间[+8.48,+13.68]。augmented为95.12、90.88、91.84，R-res **+0.96pp**，区间[-0.478,+2.375]。不能称两个子集都有确定优势。human/augmented有103父图交叉，总体区间按共同父图聚类，不把它们当独立样本。

逐题R-res相对HAWK：Text原生分数上升281/下降625题；Chart修复251/破坏101，净增150个正确答案；Real修复63/破坏66，净少3题。Text有部分分，不能把其题数差当百分点等价题数。R-res相对Full三域仍分别下降8.076、3.600、4.052pp。

## 实际时延

单位ms，固定生成16 tokens；每域事前选定8父图，每题3次重复先取中位，再取父图中位。该面板共有7条件×3域×2输出长度×8图×3重复=1008条。以下不是完整benchmark吞吐量，也不是论文H20/MME总用时。

| 条件 | TextVQA | ChartQA | RealWorldQA |
| --- | ---: | ---: | ---: |
| Full | 1891 | 1866 | 2338 |
| HAWK20 | 1650 | 1643 | 2060 |
| ＋熵 | 1684 | 1654 | 2043 |
| ＋facility | 1754 | 1749 | 2201 |
| ＋熵＋facility | 1759 | 1738 | 2186 |
| EADP20 | 1757 | 1742 | 2209 |
| R-res20 | 830 | 826 | 921 |

HAWK相对Full仅约1.15/1.14/1.14倍加速，即请求耗时降低约12–13%。R-res相对HAWK为1.99/1.99/2.24倍加速。不能把保留20%视觉token直接说成端到端5倍加速。

| 固定16的首个输出token，ms | TextVQA | ChartQA | RealWorldQA |
| --- | ---: | ---: | ---: |
| Full | 1293 | 1267 | 1728 |
| HAWK20 | 1093 | 1084 | 1492 |
| R-res20 | 267 | 262 | 357 |

自然完整QA的父图中位耗时另列：Full1403/1430/1923ms，HAWK1219/1242/1666ms，R-res357/400/519ms；HAWK/R-res约3.41/3.11/3.21倍。平均输出token数分别为Full3.85/4.42/9.15、HAWK3.85/4.48/9.08、R-res3.78/4.44/8.67。自然回答多为短答案，缩图节省编码成本的占比更大，但生成长度不同且每题不是三重复，不能与固定16混成同一种速度统计。

三种主要参考的质量—延迟图（本地归档,未入库:`Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/presentation/quality_latency.png`）及PDF（本地归档,未入库:`Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/presentation/quality_latency.pdf`），作图脚本（本地归档,未入库:`Qwen_vl/outputs/hawk_full/run_20261118/cpu_analysis_20261120/presentation/plot_quality_latency.py`）。

计时记录和源码一致表明HAWK保留完整高清视觉编码，再节省后续视觉token开销；R-res也减少视觉编码输入。没有独立LLM/prefill阶段事件，不能用wall减vision事件冒充纯LLM时间，嵌套阶段不可盲目相加。旧七臂计时及自然QA均按item/repeat hash轮换臂序，减少固定臂序偏差。

全量还暴露了小计时面板未覆盖的极大图尾部。同一TextVQA_VAL_36283、原生N16170、生成均3tokens：Full46.65秒、HAWK43.93秒、facility95.11秒、R-res4.29秒。facility该条选择阶段约51.52秒；HAWK实际K3234，R-res实际N=K3185。精确facility的高N成本是真实限制，不能只报普通图中位数。R-res由smart_resize取整，实际N逐题不保证精确等于ceil(.2N)，这里比较的是目标20%的实测工作点。

全量8265题的R-res K减HAWK目标K：8069题为负、196题为正、0题完全相同，差值范围[-63,+34]、中位-17。按题计算K比再取均值，Text为92.36%、Chart96.03%、Real96.31%；Text平均少20.148个token、Chart10.379、Real12.788。必须称“相同名义20%预算”，不能称严格相同实际K；本实验没有分离取整差异与其他表示差异的独立效应。

## 对此前问题的判断

**R-res确实是应保留的强基线，但它没有在所有任务胜HAWK。** ChartQA在本设置下形成更高质量、更低时延的实测工作点；Real差3题而快2.24倍，值得保留；Text损失5.94pp，说明文字读取是当前必须正视的短板。没有做FastV/DivPrune/CDPruner/VisionZip的完整同recipe对照，不能从本表外推它们的排名。

**本次熵移植包含文本过滤，不能再简单归因于漏了过滤。** 源码`entropy_query_weights`沿视觉轴计算熵，保留最低熵20%文本token，再按负熵温度.01加权；CPU`entropy_helper_local_equivalence`将其重建局部聚合与原EADP helpers作等价核对。随后它在HAWK实际query span上替换QK文本均值，保持其头权重及L2等处理。这足以检查“带过滤的熵加权能否改善HAWK”，但不是原EADP完整内部删模块消融：文本范围、分数载体、融合和平滑链条不同。

熵没有稳定收益；facility及组合在Text/Chart有明确负向差距且增加开销。原EADP同底座参考本身也明显弱于HAWK。合理结论是停止当前这套固定移植配置的追分，保留失败证据；不能据此证明熵在原EADP内部没有贡献。熵×facility交互区间三域均跨零，没有支持两者协同恢复的证据。

## 另一个正在运行的任务

11月19日用户授权的[R-res修复协议](rres_repair_prereg_20261119.md)是独立任务，不能与上表混为已完成新方法。11月20日10:34核验：QK targeted、QK random、高频HF均完成1536更新；低频LF在训练；20真实GPU门禁通过，尚无新任务主QA/正式计时。

共同初始TRAIN-val CE0.371261；前三臂最佳CE分别0.227841、0.249316、0.370673，LF当时最佳0.334170。QK下降主要来自Text验证域，随机对照也下降，高频臂几乎未改善。只有64条TRAIN-val题、一个seed，不能提前判定泛化增益、头机制或高频优于低频。按原授权继续四臂训练后，五臂都进入8265题全量，另720固定计时，不加候选或改参数。实际进度以[实时状态](../Qwen_vl/outputs/rres_repair/run_20261119/status.json)为准。

历史参考读取后缀问题只涉及新任务的CPU closeout：原分析器误读旧run的`results.sqlite`，实际是`results.sqlite3`。不修改冻结执行源；[单独CPU分析版本及调用说明](../Qwen_vl/outputs/rres_repair/run_20261119/cpu_analysis_20261120/history_reference_fix/README.md)修复历史引用和输出目录。默认只做预检，主数据未齐时拒绝完整评分；已实际验证预检和拒绝路径。该问题不改变训练、推理或新五臂自身评分，不能作为重新跑GPU的理由。
