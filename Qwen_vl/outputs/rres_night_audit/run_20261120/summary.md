# R-res 过夜实验汇总

图像盲核覆盖 66 道变分和 16 道同分对照。两档均可辨的字符或数字误读正向空间为 1.766pp，去除标记曝光的案例后为 0.828pp。

12 组受控反事实中，同一低清放大恢复 1 组，同高网格原图比同网格低清放大多恢复 0 组，严格错绑 0 组。原生低清定址已在 11/12 组双版正确，受控面板接近饱和。

目前证据支持按个案区分读出和源像素。已复核的单一错误类型、难度和可行性证据尚不足以达到计划中的新方法验证门槛。

全量评测退出码为 0，16,530 条自然问答和 648 条正式计时齐全。

|固定方案|TextVQA 相对 R-res pp|TextVQA 固定16时延变化|ChartQA 相对 R-res pp|人写颜色题变化 pp|预定参考门槛|
|---|---:|---:|---:|---:|---|
|固定 +6%|+1.258|+1.35%|+0.280|-1.293|未通过|
|固定 +12%|+1.366|+2.87%|+0.680|-0.431|未通过|

固定分辨率对照用于选择比较工作点。逐域配对区间与原生网格见全量报告。

[图像盲核](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_night_audit/run_20261120/analysis/report.md) · [字段反事实](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_night_binding/run_20261120/analysis/report.md) · [全量运行状态](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_night_uniform/run_20261120/status.json)

[全量报告](/media/disk2/YZX/research/EADP/Qwen_vl/outputs/rres_night_uniform/run_20261120/analysis/report.md)
