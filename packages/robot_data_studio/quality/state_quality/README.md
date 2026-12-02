# 状态质量算子 v1.0（state-quality-v1.0）

评估机械臂“动得好不好”。一次读一个 episode 或一个 cache 子任务，在原生状态时钟上检查左右臂实测关节位置，输出 1–5 档、是否建议去除和逐条证据。只读源数据，CPU 运行，依赖 NumPy、SciPy 与 PyArrow（`pip install -e '.[technical-quality]'`）。不读 action、任务文本、物体、子任务描述和旧质量分。

能检出的问题：

- **振荡**：快速折返（来回抖动）、准静止微颤、移动中振荡。
- **节奏**：频繁顿挫（同向移动中接近停住的反复降速）。
- **数据**：state 断点、状态时序错乱（坏数据，不打分）、状态时钟不规则（只标记）、LingYu 状态行交错重复（插值修复）。

证据一次提取、落在源时钟的半开区间上，任意子任务区间按真实重叠秒数打分，重切子任务不需要重新提取。分数与子任务时长无关。

## 跑通一个真实样本

在仓库根目录执行（`PYTHONPATH=packages`，或先 `pip install -e '.[technical-quality]'`）：

```bash
python -m robot_data_studio.quality.state_quality.run_operator build \
  packages/robot_data_studio/quality/state_quality/validation/example-s1-manifest.json /tmp/s1.json
python -m robot_data_studio.quality.state_quality.run_operator score /tmp/s1.json \
  --windows packages/robot_data_studio/quality/state_quality/validation/example-s1-windows.json
```

星尘 S1「办公收纳」第 75 集，5 个子任务中第 2 个为 4 档（有少量证据），其余为 5 档。完整输出见 [example-s1-scores.json](validation/example-s1-scores.json)。

cache 子任务（`.pt`）直接整段打分，每行一个 JSON：

```bash
python -m robot_data_studio.quality.state_quality.run_operator cache ITEM.pt [ITEM.pt ...] \
  --workers 8 --out /tmp/state-quality.jsonl
```

只解析 `.pt` 里的 `labels.state` 张量（不需要 torch，不读视频 latent），按每行 hold age 或源时间戳还原原生采样时钟。

## 输入与输出

| 输入 | 约定 |
|---|---|
| manifest | `episode_id`、`interval`、`info`（LeRobot `meta/info.json`）、`data`（parquet）、`timestamp`、`fps`、`parts`。默认只评名字以 `arm` 结尾的部位，`motion_parts` 可指定。 |
| 部位声明 | `state.column` / `state.names`、`unit`、`noise_floor`（可分辨峰谷幅度，臂关节 0.015 rad），可选 `masked_intervals`、`period`、`scale` / `bias` / `clip`。所有门槛写成 `noise_floor` 的倍数。 |
| cache 子任务 | `labels.state` 的 `values`、`mask`、`seconds`、`row_valid` 与 `hold_age_s` / `hold_age_ns` / `source_seconds`。左臂槽 0–6、右臂槽 7–13。 |

| 输出字段 | 含义 |
|---|---|
| `grade`、`label` | 子任务分档 1–5；`bad_data`（时序错乱，不打分）或 `unscored_*`（手臂几乎不动、不足 1 秒、无臂状态、读取失败）。 |
| `remove`、`reasons` | 推荐规则下是否去除及原因：`bad_data`、`evidence_share`、`pilot2_low`、`state_discontinuity`。`grade <= 3` 或坏数据当且仅当去除。 |
| `state_quality`、`pilot2_grade`、`window_grade` | 连续分 `5 − 4 × (0.7 × 平均损伤 + 0.3 × 最坏 0.5 秒损伤)`、基础整数档、按 8% 封顶的窗口档。 |
| `defect_share`、`share_oscillation`、`share_stop_go` | 证据覆盖的时间占可观测时长的比例（总计、振荡类、顿挫）。 |
| `evidence` | 逐条证据：部位、类型、起止秒、关节、幅度、频率；`diagnostic_only` 表示只作诊断。 |
| `review_required`、`state_clock_irregular` | 有断点；状态时钟不规则（只标记）。 |

## 判定规则

| 证据 | 判定 |
|---|---|
| 快速折返 | 同一关节 2.5–8 Hz、至少 3 个交替行程、幅度 ≥15 mrad；手臂低频速度 ≥1.5 rad/s 时只作诊断 |
| 准静止微颤 | 同样的折返检测，幅度门槛 6 mrad，只在手臂低频速度 <0.25 rad/s 时计入 |
| 移动中振荡 | 2.5 Hz 高通后至少 6 个等幅、等周期的半周期，单程幅度 ≥30 mrad；≥1.5 rad/s 时只作诊断 |
| 频繁顿挫 | 6 秒内至少 4 次同向深降速，两侧峰速 ≥0.15 rad/s，断点前后 0.3 秒内的不计，每次计 0.5 秒 |
| 状态时序错乱 | 前后各扩 3 秒，移动帧 ≥40、逆向帧 ≥10%，且去趋势逐帧增量一阶自相关 ≤ −0.25：坏数据 |
| 状态时钟不规则 | 不规则度 ≥0.08 且自相关 ≤ −0.25，或 ≥0.25 且自相关不为正：照常打分并标记，整段先 5 Hz 低通再提取证据，不采用基础整数档 |

子任务去除（`rules.py`）：坏数据、证据占比 ≥4%（含顿挫）、基础整数档 ≤3（只在时钟规则时采用）、state 断点，任一成立即去除。分档：5 无证据；4 占比在 (0, 4%) 或基础档 4；3 占比 ≥4%、基础档 3 或有断点；2 / 1 为基础档。

## 验证

- 人工标签（第六到八轮，星尘 S1、LingYu 的 49 个 6 秒窗口）：窗口档 ≤3 的 TP / FP / FN / TN 为 17 / 1 / 4 / 24，基础档为 5 / 0 / 16 / 25，推荐去除规则为 18 / 1 / 3 / 25。逐窗结果见 [labeled-windows.json](validation/labeled-windows.json)。
- cache 全量（14 个数据集、4,500,530 个子任务、14,195 小时）：推荐规则去除 1.75% 的子任务（时长 1.98%），读取错误为 0。
- 本包与实验代码逐项一致：cache 分层抽样 1,740 个子任务的分数、各级分档、占比、各类标记和去除原因，3 个原始 episode 的证据与各窗口结果，以及 49 个人工标签窗口。
- `tests/quality/test_state_quality.py` 只用合成数据：干净动作与时长无关、静止微颤、移动中振荡、频繁顿挫、时序错乱、时钟不规则、行交错重复、去除规则与分档一致、`.pt` 读取与原生时钟还原、命令行往返。

## 已知限制

- 轻微抖动、降速不到 70% 的迟疑、快于 1.5 rad/s 的移动中振荡检不出；夹爪反复开合只作诊断。
- 门槛只在 S1、LingYu 上调过。顿挫在其他本体上的视频佐证接近偶然，用于新本体前建议先做人工盲评。
- 时钟不规则的数据整段低通后，5 Hz 以上的抖动和短于约 0.2 秒的停顿测不出。
- 擦拭、衣物装袋等任务本身的往返会计为抖动；如需区分由下游按任务语义处理。
- 4% 门槛是取舍，不是人工标定。

算子文档：[state-quality-v1.0 | 状态质量算子-v1.0](https://kcnwur2stqc7.feishu.cn/wiki/EEfNwQ8klijlXvkujwkcOVmknyd)
