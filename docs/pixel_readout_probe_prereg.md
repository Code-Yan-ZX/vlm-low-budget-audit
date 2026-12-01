# 低清像素与表征尺度／读取的有界鉴别

日期：2026-11-16。用户已要求直接追加研究，并进一步强调急需下一步判断。本次只运行一个无训练鉴别；旧多页面板与旧队列不续跑，不宣称已有新方法。

## 为什么现在做这个

多页P1追加17题AI盲化参考核对：full5正确、q4为4、R-res6、mean6；full对的5题R-res全部正确。结合旧6题，没有支持继续扩跑该工作负载的full正确/R-res破坏案例。此判定仅限3份短token文档，不能否定一般视觉记忆。

已有单图基准提供更明确的候选缺口：TextVQA共同未截断4999题中435题full原生指标满分/Rres零分，三seed学生一致恢复325；反向64题。InfoVQA2796题中505、三seed一致恢复140、反向78。均为既有暴露数据的指标判定，不是人工语义金标准；学生仍先完整编码、更慢，不能冒称高效方法。

固定8+8家族AI像素审进一步发现：低清读错邻文字／同图字段、别名导致假零分和小字脆弱性并存。不能统一归因于不可逆像素丢失。下一笔计算只分辨当前低清信号经尺度／通用读取引导能否恢复，先不设计压缩器。

## 样本与五个条件

TextVQA旧公开VAL暴露诊断样本，32个不同source-pixel父图。按固定顺序和question+parent hash，从full1/Rres0、Rres1/full0、两者1、两者0四层各取8题；跨层parent互斥，不按student恢复排序。分层依据只在CPU私密选样文件，GPU公共manifest无gold/stratum/学生标签。gold、旧预测targets另存。它不是新的确认集，四层等量结果不得当TextVQA总体准确率。

1. native full1024，旧prompt，1024视觉token；旧自然结果复用。
2. native Rres512，旧prompt，256视觉token；旧自然结果复用。
3. 实际native Rres512的同一RGB，固定PIL BICUBIC放大1024，再do_resize=False原生processor，旧prompt。禁止先从full1024另降采样来代替真实低清输入，也禁止再次智能缩放。
4. 与2完全相同像素，原问题后、原concise suffix前加入固定通用定位指令：Read the exact text at the location named in the question. Do not substitute a nearby label.
5. 与2完全相同像素、位置同4的中性指令：Please use the provided image to give a direct, clear, and concise answer to the question.

两句均加前导换行。CPU实测每句20token、全部32题拼接原suffix后的总token长度相同。指令不含gold、证据框或正确section。旧suffix严格保留为“Please answer concisely with short words or phrases when possible.”，不使用多页文档新suffix。

## 门禁、计数与成本

CPU由原固定分辨率wrapper捕获真正512RGB、归一化pixel_values、IDs、grid，全部32项重入override逐位一致；绑定原图/源model metadata/旧prompt/targets与manifest SHA。512各prompt臂同像素/256token，full与LR-up同1024token网格；原生三DS和mRoPE保持。存实际RGB、矩阵与SHA。

GPU先对固定2题的full/Rres各做native缓存生成和stock完整生成的cap8自然身份对照，同时对旧target前缀，原始输出先写再检查；最多8次生成。全保留V和三DS与原生一致，任一失败先停止、保留差异，不改阈值或换题。

3新臂×32题=96新自然QA，原2臂64个旧自然结果仅作旧参照，不重复登记新样本。自然cap128、greedy、EOS正常，截断留分母。独立固定hash8题×5臂×3重复×固定16token=120计时；计时8题层分布不均，只报告条件成本，不代表总体。原生门禁最多8次（总224生成；如实现需其他独立warmup须在最多12次额外调用内预先登记）。

GPU post-load900秒硬预算，模型载入另记；编译如发生单列且计入900秒。自然与固定长度计时分开。每条请求重新计入真实预处理、放大、完整encoder、所有LLM token与decode；科研RGB/输入身份审计单列不混进推理优势。LR-up明显增加计算，本诊断不宣称部署更快。对称报告当前全部5条件实际成本，旧计时不能直接复用。桌面共享GPU，只作探索时序；不结束其他进程。

所有source、旧tokens来源、输入与模型metadata快照，新脚本隔离旧源；导航复制入run不绑定live路径。单一owner、逐条fsync、阶段与逐token停止检查；不通过门禁不会继续96新QA。

## 判读与停止

按四个stratum分别报告完整原回答、原生TextVQA共识分、修复与破坏，不能把通用指令的多字输出变化当语义改进。独立AI参考检查需标AI，不能冒充人工；没有外部judge。

主要观察是8个full1/Rres0家族中的修复，并同时看8个两者正确的保全和反向8题。至少4/8损失题恢复到原生满分且两者正确层至少7/8保全，只作为值得提出下一机制假设的探索门槛，不作总体统计证据。低于该门槛不自动增加样本或调prompt。

LR-up恢复能削弱“只有不可逆像素丢失才导致失败”的解释，但不证明模型真正读到了全部512细节，更不能独归因encoder或LLM；语言先验／猜测／格式仍保留。通用定位相对等长中性引导的特异收益才支持简单读取解释。LR-up不恢复也不能证明像素信息已不可逆丢失。

如果简单通用引导已覆盖问题，登记强简单参考，不包装为新方法；如果只有昂贵LR-up恢复，才考虑有无低成本表征对齐机会，必须再查直接已有方法并计全部成本；若没有清楚模式，本次机制诊断停止。此run不自动训练、恢复旧学生、扩大候选池或继承旧36校准。
