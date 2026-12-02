# 视觉质量算子 v1.0（visual-quality-v1.0）

评估相机画面的技术质量。逐路相机在源时钟上检测可定位的画面缺陷，给出绝对缺陷分：不用数据集内配额，分数跨数据集可比。只看画面本身，不读动作、任务、物体和子任务描述。只读源数据，CPU 运行，依赖 NumPy、SciPy、Pillow、PyAV 与 h5py（`pip install -e '.[technical-quality]'`）。

与 `quality/visual_quality.py`（Web 过滤管线的逐帧清晰度、亮度检查）相互独立。

能检出的缺陷：

- **花屏**：解码器报告的损坏帧、近全画面饱和绿屏、单帧粗颗粒花屏。
- **编码**：压缩块效应（原分辨率亮度图上对齐 8 / 16 像素网格的方块边界）、局部马赛克。
- **曝光**：全黑 / 全白整帧，局部欠曝 / 过曝。
- **清晰度**：局部模糊。

冻结 / 卡帧不在本算子范围（静止画面与冻结难以区分）。

## 跑通一个真实样本

在仓库根目录执行（`PYTHONPATH=packages`，或先 `pip install -e '.[technical-quality]'`）：

```bash
python -m robot_data_studio.quality.visual_technical.run_operator build \
  packages/robot_data_studio/quality/visual_technical/validation/example-s1-manifest.json /tmp/s1-visual.json --workers 3
python -m robot_data_studio.quality.visual_technical.run_operator score /tmp/s1-visual.json \
  --windows packages/robot_data_studio/quality/visual_technical/validation/example-s1-windows.json
```

星尘 S1「办公收纳」第 75 集三路相机，5 个子任务的视觉分在 4.93–4.97 之间，均为 5 档。完整输出见 [example-s1-scores.json](validation/example-s1-scores.json)。

cache 子任务按 `.pt` 里记录的视频来源读取画面，输入为 JSONL，每行一个子任务：

```bash
# {"item": ".../items/ab/abcd.pt", "t0": 12.4, "t1": 18.9}
# {"item": ".../items/cd/cdef.pt", "t0": 0.0, "t1": 6.2, "videos": {"primary": {"path": "...mp4", "eye": "full", "offset_s": 0.0}}}
python -m robot_data_studio.quality.visual_technical.run_operator cache items.jsonl --workers 8 --out /tmp/visual.jsonl
```

`t0` / `t1` 是子任务在 episode 时钟上的起止秒（cache 索引的 `segment_time_s`）。支持 LeRobot / 逐集 mp4、RDT hdf5 内的 JPEG 帧、AgiBot World tar 包内的 mp4 成员（`#agmember=offset,size`）。星尘 S1、LingYu 的 cache 条目没有记录视频来源，需要用 `videos` 给出原始视频及时间偏移。只有 mcap 的来源暂不支持。挂载路径别名见 `cache.PATH_MAPS`。

## 输入与输出

| 输入 | 约定 |
|---|---|
| manifest | `episode_id`、`interval`、`views`：每路 `path`、`fps`、可选 `eye`（双目取 `left` / `right` 半幅）、`offset_s`、`visual_stride`、`fixed_cadence`。`video_views` 指定参与评分的视角。 |
| 解码 | 每 8 秒分块顺序解码，两侧各带至多 1.5 秒上下文。原生帧率缩略图查花屏，约 8 fps、宽 ≤384 像素的空间样本查曝光 / 模糊 / 马赛克，原分辨率亮度图查压缩块。 |

| 输出字段 | 含义 |
|---|---|
| `visual_quality` / `score`、`grade` | 连续分与 1–5 档；可用覆盖不足 80% 或可评时间不足 0.25 秒时为空并给出 `status`。 |
| `view_scores` | 逐路相机的分数。 |
| `defect_seconds` / `defects` | 各缺陷覆盖的秒数（逐路相加）。 |
| 轨迹行（sidecar） | 逐路非重叠的 `[start_s, end_s)`、损伤 0–1（不可观测为空）、缺陷类型、诊断（`unresolved_*`、`spatial_sampling_gap`、`unobserved_source_time`）。 |

缺帧、解码失败或文件缺失记为不可观测，不当作零分或满分。

## 打分

每个时刻的损伤 = 缺陷强度 × 受影响面积占比（重叠框取最大值后积分）。强度：解码损坏 1.0，全黑 / 全白 0.98，绿屏与粗颗粒花屏 0.95，压缩块至多 0.75（随块分数增大），欠曝 / 过曝 / 马赛克 0.8，模糊 0.65。区间分 `5 − 4 × (0.7 × 平均损伤 + 0.3 × 最坏 0.5 秒损伤)`，多路相机等权平均。局部候选必须比前后 0.24–1.26 秒的同一块明显更差，稳定的暗区或平坦区域只记 `unresolved` 诊断。

## 验证

- 受控回放（正式 cache 原片：RoCo、星尘 S1、LingYu 各 4 个 episode，中央 1 秒注入）：短时绿屏、粗粒花屏、全黑、全白、局部欠曝、局部过曝均 12/12 检出；局部失焦、局部马赛克 9/12；细粒花屏 0/12。只有全黑、全白能把那 1 秒打到 3 档及以下。
- 真实 H.264 编码（同 12 段，16 / 80 / 1000 kb/s）：压缩块候选依次 10/12、2/12、0/12；低码率只有 1/12 段整窗到 1–3 档。
- 第六轮人评 6 条画质片段均为“没有可见缺陷”，本算子均为 5 档。
- cache 抽样（10 个有视频的数据集，每种本体至多 400 个子任务，共 8,861 个）：5 档 99.4%、4 档 0.6%（主要是 rdt），没有 3 档及以下；最低 4.005，中位数 4.93。分数据集结果见 [cache-sample.json](validation/cache-sample.json)。
- 本包与实验代码逐项一致：上述抽样中分层取 80 个子任务（覆盖全部 10 个数据集和四类视频源），以及 S1 示例 episode 三路相机的轨迹与各窗口分数。
- `tests/quality/test_visual_technical.py` 只用合成画面：干净画面无候选，局部欠曝 / 过曝 / 模糊 / 马赛克的时间与位置，压缩块，全黑与绿屏，多路平均，合成 mp4 端到端，文件缺失，命令行往返，cache 条目视频来源解析。

## 已知限制

- 分数区分度低：局部缺陷按面积加权并在视角间平均，很难打到 4 档以下；1–5 档没有人工标定，整数档只适合拦截全黑、全白、花屏这类整帧问题。
- 运动的腕部相机上局部误报多：黑色物体会被报欠曝，无纹理台面会被报模糊；运动模糊与失焦无法区分。腕部相机的局部候选需人工复核后再作为扣分依据。
- 细粒花屏、局部错块、永久彩条、长期花屏未覆盖；低码率造成纹理丢失但没有方块边界时会漏；只看灰度，单色通道截断会漏。

算子文档：[visual-quality-v1.0 | 视觉质量算子-v1.0](https://kcnwur2stqc7.feishu.cn/wiki/KynFwfaAYiH8orkqkEZcqb4Vnwf)
