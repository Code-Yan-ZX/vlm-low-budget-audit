# R-res 后段字段重新定位

原始照片及人写问题共 30 道，其中 19 道为已核对的可见字段错误，11 道为原生正确对照。本轮原生重跑仍错 19 道。

在 1 道仍错题上，后段目标框准确转写，且原生、后段零偏置及后段错误区域都没有读对。前段目标框也读对其中 0 道。后段目标框使 0 道原生正确对照失分。

## 字面转写和延迟

| 条件 | 历史错误组准确转写 | 本轮原生仍错组准确转写 | 保护组准确转写 | 固定 16 均值 ms | 首 token 均值 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| rres20 | 0/19 | 0/19 | 11/11 | 821.66 | 260.42 |
| late_zero | 0/19 | 0/19 | 11/11 | 819.22 | 255.17 |
| late_target | 1/19 | 1/19 | 11/11 | 905.00 | 263.34 |
| late_control | 0/19 | 0/19 | 9/11 | 907.41 | 262.47 |
| early_target | 0/19 | 0/19 | 11/11 | 900.82 | 263.03 |
| early_zero | 0/19 | 0/19 | 11/11 | 830.71 | 264.74 |

## 历史错误组配对比较

百分点评分差的 95% 区间按父图进行有放回抽样。区域框经目检预先标注，样本按历史错误富集。

| 条件 | 对照 | 字面转写得／失 | 字面转写差［区间］ | TextVQA 十票共识分差［区间］ |
| --- | --- | ---: | ---: | ---: |
| late_target | late_control | 1／0 | +5.26 ［+0.00, +15.79］ | +5.26 ［+0.00, +15.79］ |
| late_target | late_zero | 1／0 | +5.26 ［+0.00, +15.79］ | +5.26 ［+0.00, +15.79］ |
| late_target | rres20 | 1／0 | +5.26 ［+0.00, +15.79］ | +5.26 ［+0.00, +15.79］ |
| late_control | late_zero | 0／0 | +0.00 ［+0.00, +0.00］ | +0.00 ［+0.00, +0.00］ |
| late_zero | rres20 | 0／0 | +0.00 ［+0.00, +0.00］ | +0.00 ［+0.00, +0.00］ |
| early_target | early_zero | 0／0 | +0.00 ［+0.00, +0.00］ | +0.00 ［+0.00, +0.00］ |
| early_target | rres20 | 0／0 | +0.00 ［+0.00, +0.00］ | +0.00 ［+0.00, +0.00］ |
| early_zero | rres20 | 0／0 | +0.00 ［+0.00, +0.00］ | +0.00 ［+0.00, +0.00］ |
| late_target | early_target | 1／0 | +5.26 ［+0.00, +15.79］ | +5.26 ［+0.00, +15.79］ |

## 逐题输出

| 题号 | 分组 | 核对字面 | rres20 | late_zero | late_target | late_control | early_target | early_zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TextVQA_TRAIN_15068 | visible_error | 49.5 | 70.5 | 70.5 | 70.5 | 70.5 | 70.5 | 70.5 |
| TextVQA_TRAIN_4679 | visible_error | John Chapman | MEN CHAPMAN | MEN CHAPMAN | MEN CHAPMAN | MEN CHAPMAN | MEN CHAPMAN | MEN CHAPMAN |
| TextVQA_TRAIN_33599 | visible_error | GOAST | GOAS | GOAS | GOAS | Opus Dei | GOAS | GOAS |
| TextVQA_TRAIN_21187 | visible_error | SATIN | SATKIN | Satini | SATKIN | SATKIN | SATKIN | SATKIN |
| TextVQA_TRAIN_2192 | visible_error | Tokyo Bullet | BMG | BMG | BMG | artificial eye | BMG | BMG |
| TextVQA_TRAIN_3988 | visible_error | Maldon Grammar School | malton chambers | malton chambers | malton chambers | malton chambers | malton chambers | malton chambers |
| TextVQA_TRAIN_25357 | visible_error | Joe's | Joel | Joel | joe | Joel | Joel | Joel |
| TextVQA_TRAIN_11054 | visible_error | 169 g | 16.9g | 16.9g | 16.9g | 16.9g | 16.9g | 16.9g |
| TextVQA_TRAIN_9064 | visible_error | 2012 | 2015 | 2015 | 2015 | 2015 | 2015 | 2015 |
| TextVQA_TRAIN_20132 | visible_error | 27 | 17 | 17 | 17 | 17 | 17 | 17 |
| TextVQA_TRAIN_12895 | visible_error | abc | def | def | def | def | def | def |
| TextVQA_TRAIN_29064 | visible_error | VI | VII | IX | VII | IX | IX | IX |
| TextVQA_TRAIN_16330 | visible_error | ace of hearts | ace of spades | ace of spades | ace of spades | ace of spades | ace of spades | ace of spades |
| TextVQA_TRAIN_33171 | visible_error | M | W | W | W | W | W | W |
| TextVQA_TRAIN_8187 | visible_error | LOTTERY FUNDED | united kingdom | united kingdom | united kingdom | united kingdom | united kingdom | university postbox |
| TextVQA_TRAIN_28595 | visible_error | S | a | a | a | a | a | a |
| TextVQA_TRAIN_15296 | protection | EZLN | ezln | ezln | ezln | ezln | ezln | ezln |
| TextVQA_TRAIN_23154 | protection | 15 | 15 | 15 | 15 | 15 | 15 | 15 |
| TextVQA_TRAIN_7129 | protection | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| TextVQA_TRAIN_13272 | protection | Samsung | Samsung | Samsung | Samsung | Samsung | Samsung | Samsung |
| TextVQA_TRAIN_10535 | protection | Star Wars | Star Wars | Star Wars | Star Wars | Futurama | Star Wars | Star Wars |
| TextVQA_TRAIN_26065 | protection | ANA Happy Holidays | ANA Happy Holidays | ANA Happy Holidays | ANA Happy Holidays | ANA Happy Holidays | ANA Happy Holidays | ANA Happy Holidays |
| TextVQA_TRAIN_10837 | protection | Pharmacy | Pharmacy | Pharmacy | Pharmacy | Pharmacy | Pharmacy | Pharmacy |
| TextVQA_TRAIN_11385 | protection | RIPPER | ripper | ripper | Ripper | Khaos | ripper | ripper |
| TextVQA_VAL_36664 | protection | Martha Foley and David Burnett | martha foley and david burnett | martha foley and david burnett | martha foley and david burnett | martha foley and david burnett | martha foley and david burnett | martha foley and david burnett |
| TextVQA_VAL_38505 | protection | Jaime Albarran | jaime albarran | jaime albarran | Jaime Albarran | jaime albarran | jaime albarran | jaime albarran |
| TextVQA_VAL_35700 | visible_error | S | l | l | s | l | l | l |
| TextVQA_VAL_36897 | visible_error | 11:05 PM | 11:09 PM | 11:09 PM | 11:09 PM | 11:09 PM | 11:09 PM | 11:09 PM |
| TextVQA_VAL_35781 | protection | 160 | 160 | 160 | 160 | 160 | 160 | 160 |
| TextVQA_VAL_34766 | visible_error | ROSEBUD | rosedale | rosedale | rosedale | rosedale | rosedale | rosedale |

## 运行复核

逐条复核 180 条自然回答、96 条正式计时、12 条门禁、6 条暖机及 112 项冻结依赖。各配对臂使用同一原始问题、R-res RGB、输入 ID、视觉网格和视觉 token 数，并各执行一次视觉编码。固定 16 门禁逐位复核处理器张量、视觉嵌入、mRoPE 和缓存位置。

字面比较统一大小写、Unicode 形式、空格和末尾句号、问号及感叹号。十票共识使用冻结的原生评分实现，原始回答及逐题两种分数均保存在 [JSON 报告](report.json)。已知干扰字段、配对修复题号以及零偏置的首 logits 和固定长度 token 身份也可逐项核对。

## 注册配对检验和早晚净差

字面转写的双侧精确配对检验以目标独对与对照独对为输入。早晚净差从后段目标相对后段零偏置的差值中减去早段对应差值，区间按父图重采样。

| 分组 | 后段目标独对／对照框独对 | 后段目标与对照框 p | 后段目标与零偏置 p | 早段目标与零偏置 p | 早晚字面净差 pp | 早晚官方分数净差 pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| visible_error | 1／0 | 1 | 1 | 1 | +5.26 ［+0.00, +15.79］ | +5.26 ［+0.00, +15.79］ |
| protection | 2／0 | 0.5 | 1 | 1 | +0.00 ［+0.00, +0.00］ | +0.00 ［+0.00, +0.00］ |
| still_wrong_stock | 1／0 | 1 | 1 | 1 | +5.26 ［+0.00, +15.79］ | +5.26 ［+0.00, +15.79］ |

## 可见错误逐题核对

严格错绑组要求历史原生答案与目检确认的可见对照字段字面相符。

| 分组 | 题号 | 历史原答 | 目标字面 | 可见对照字面 | rres20 | late_zero | late_target | late_control | early_target | early_zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 严格错绑 | TextVQA_TRAIN_12895 | def | abc | def | def | def | def | def | def | def |
| 严格错绑 | TextVQA_TRAIN_29064 | VII | VI | VII | VII | IX | VII | IX | IX | IX |
| 严格错绑 | TextVQA_VAL_35700 | l | S | L | l | l | s | l | l | l |
| 其余可见读字错误 | TextVQA_TRAIN_15068 | 70.5 | 49.5 | 31.0 | 70.5 | 70.5 | 70.5 | 70.5 | 70.5 | 70.5 |
| 其余可见读字错误 | TextVQA_TRAIN_4679 | MEN CHAPMAN | John Chapman | Monica Chapman | MEN CHAPMAN | MEN CHAPMAN | MEN CHAPMAN | MEN CHAPMAN | MEN CHAPMAN | MEN CHAPMAN |
| 其余可见读字错误 | TextVQA_TRAIN_33599 | GOAS | GOAST | OPUS DEI | GOAS | GOAS | GOAS | Opus Dei | GOAS | GOAS |
| 其余可见读字错误 | TextVQA_TRAIN_21187 | SATKIN | SATIN | Mets | SATKIN | Satini | SATKIN | SATKIN | SATKIN | SATKIN |
| 其余可见读字错误 | TextVQA_TRAIN_2192 | BMG | Tokyo Bullet | Artificial Eye | BMG | BMG | BMG | artificial eye | BMG | BMG |
| 其余可见读字错误 | TextVQA_TRAIN_3988 | malton chambers | Maldon Grammar School | Nicholas Nickleby | malton chambers | malton chambers | malton chambers | malton chambers | malton chambers | malton chambers |
| 其余可见读字错误 | TextVQA_TRAIN_25357 | Joel | Joe's | FORTES | Joel | Joel | joe | Joel | Joel | Joel |
| 其余可见读字错误 | TextVQA_TRAIN_11054 | 16.9g | 169 g | TANITA | 16.9g | 16.9g | 16.9g | 16.9g | 16.9g | 16.9g |
| 其余可见读字错误 | TextVQA_TRAIN_9064 | 2015 | 2012 | LIBERTY | 2015 | 2015 | 2015 | 2015 | 2015 | 2015 |
| 其余可见读字错误 | TextVQA_TRAIN_20132 | 17 | 27 | 18 | 17 | 17 | 17 | 17 | 17 | 17 |
| 其余可见读字错误 | TextVQA_TRAIN_16330 | ace of spades | ace of hearts | — | ace of spades | ace of spades | ace of spades | ace of spades | ace of spades | ace of spades |
| 其余可见读字错误 | TextVQA_TRAIN_33171 | W | M | Maryland | W | W | W | W | W | W |
| 其余可见读字错误 | TextVQA_TRAIN_8187 | united kingdom | LOTTERY FUNDED | — | united kingdom | united kingdom | united kingdom | united kingdom | united kingdom | university postbox |
| 其余可见读字错误 | TextVQA_TRAIN_28595 | a | S | — | a | a | a | a | a | a |
| 其余可见读字错误 | TextVQA_VAL_36897 | 11:09 PM | 11:05 PM | — | 11:09 PM | 11:09 PM | 11:09 PM | 11:09 PM | 11:09 PM | 11:09 PM |
| 其余可见读字错误 | TextVQA_VAL_34766 | rosedale | ROSEBUD | — | rosedale | rosedale | rosedale | rosedale | rosedale | rosedale |
