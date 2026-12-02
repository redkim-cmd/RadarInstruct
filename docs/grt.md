# GRT 指令标注

给定对齐的相机语义图和 GRT 逐像素预测，这个入口可以生成存在性、方向问答、单类与多类语义分割候选。提供实例掩码和事实后，还可以生成距离问答、方向指代、距离指代和距离推理。每条分割指令都附有对应的参考掩码。

## 原始数据和模型

I/Q-1M 官方分发同时提供原始序列和预训练 GRT 检查点，可以按采集设置或单条序列下载。标注流程需要相机语义参考和与对应雷达帧对齐的语义分割预测。原论文代码和 NRDK 参考实现提供上游模型的配置与用法。[I/Q-1M 数据与权重下载](https://radarml.github.io/red-rover/iq1m/osn/) · [序列目录与数据格式](https://radarml.github.io/red-rover/iq1m/) · [GRT 原论文代码](https://github.com/WiseLabCMU/grt) · [NRDK GRT 参考实现](https://radarml.github.io/nrdk/grt/)

## 准备输入

每个雷达帧占 JSONL 文件的一行。下例使用相对于清单目录的输入路径。帧号从 0 开始。

```json
{"frame_uid":"frame001","sequence":"outdoor/site/sequence","radar_index":42,"camera_index":21,"split":"train","masks":"frames/frame001/masks.npz","prediction":"frames/frame001/prediction.npy","facts":"frames/frame001/facts.json"}
```

| 字段 | 内容 |
| --- | --- |
| `masks` | NPZ 中的 `semantic` 是形状为 160 × 160 的相机参考类别图。每个实例另存一个同尺寸的二值数组，键为 `instance_id`。单做语义标注时，仅需 `semantic`。 |
| `prediction` | GRT 对同一雷达帧预测的 160 × 160 整型类别 ID 数组，保存为 NPY。如果已有逐序列 HDF5 候选库，可以省略该字段，使用下方的 `--prediction-pool`。 |
| `facts` | 可选。使用 RQA 帧目录或下文实例提取步骤写出的 `facts.json`。其中包括帧索引、实例中心、实例覆盖完整性、同步信息、投影点数、距离和掩码质量。 |
| `split` | 沿用上游帧划分。对于 `test` 和 `benchmark`，清单还需记录上游 GRT 预训练清单核实过的 `"grt_pretraining_roles":["test"]`。 |

两个类别图使用相同的类别序号。0 到 7 依次为顶面、地面、植被、其他物体、行人、天空、建筑结构和车辆。“其他物体”保留在参考图中，作为背景竞争类别，不作为指令目标。

## 生成候选

```bash
python -m radarinstruct.data_construction.grt_instructions \
  --manifest frames.jsonl --output work/grt-labels \
  --seed "$SEED" --max-semantic-combinations "$MAX_SEMANTIC_COMBINATIONS"
```

运行前设置整数随机种子 `SEED` 和每帧尝试的多类组合数上限 `MAX_SEMANTIC_COMBINATIONS`。组合数上限填 0 表示枚举所有可选组合。这两个值写入 `summary.json`，保留它们便于复现。

使用原有 GRT 候选库时，在命令末尾添加 `--prediction-pool data/grt-pool`。程序从 `sequences/<序列路径中的斜杠换为双下划线>.h5` 读取 `prediction[radar_index]`，同时核对 `status` 与 `camera_index`。

输出目录须为新路径。结果包括以下文件。

- `instructions.jsonl` 每行包含一条候选指令、标准答案、生成谓词、帧索引和证据引用。问答记录带选项和正确字母，分割记录带 `<SEG>` 和相对掩码路径。
- `masks/` 和 `farthest_masks/` 保存像素值为 0 或 255 的二值 PNG。
- `evidence/` 记录每帧各类 IoU、精确率、召回率、像素数和源文件摘要，可与原始证据交叉检查。
- `summary.json` 汇总各划分、题型的候选数。此阶段保留满足条件的候选，同一帧可以生成多条。正式八题型数据集的配额、选项平衡和 Arrow 导出属于后续步骤。

候选帧要求所有显著类别均通过类别一致性检查，或至少有一个合格的行人或车辆类。HDF5 输入同时遵守原候选库的类别筛选标记。正样本类别需要至少 25 个参考像素，且 GRT 对该类的 IoU、精确率、召回率分别达到 0.70、0.80、0.80。方向问答还会在九宫格区域内重算主导类别与一致性。分割目标始终取自独立的相机参考。距离标签使用近同步 LiDAR 可见表面的距离中位数，要求投影点数超过 20，雷达与 LiDAR、相机与 LiDAR 的时间差均至多为 25 ms。最近与最远推理分别检查相邻距离间隔是否超过 0.6 m，缺少同类实例证据的帧会跳过相应题型。

## 方向题分组抽样

需要将方向候选重新组织为选项均衡的题组时，可调用 `grt_instructions.direction_balance.select_quartets`。每组包含同一区域、相同选项的四道题，各选项恰好正确一次。调用方指定目标题数 `target`、时间桶宽度 `bucket_seconds`、排序种子 `seed`，以及以下非负代价。目标数须能被四整除。

- `new_frame_cost` 是使用一个不在 `current_uids` 中的帧所付的代价。
- `region_deviation_cost` 是区域题组数与均衡配额每相差一组所付的代价。
- `seeded_order_cost` 缩放每个候选帧依种子生成的排序代价。每项取值在零至此上限之间。

选择器在时序和选项约束下最小化总代价，代价填零可取消该项偏好。

## 从 IQ-1M 生成实例事实

已有 RQA 的帧级事实和掩码可直接用作上述输入。需要扩展到新的原始帧时，可使用原生 RGB 上的 YOLO 检测框和 SAM 2 掩码，结合 LiDAR 投影生成实例。此步骤使用 CUDA、Ultralytics 和 SAM 2，在本机准备相应模型环境与权重。

1. 按采集平台设置原始序列根目录、雷达在 LiDAR 坐标系中的位置、模型目录和 GPU。配置路径相对于命令的运行目录。权重文件名为 `yolo11x.pt` 和 `sam2.1_hiera_small.pt`。[配置样例](../configs/grt/instances.json)
2. 在配置的 `annotation_root` 下放置与原始序列匹配的 `calibration.json`。它使用 RQA 相机–LiDAR 标定格式，包含相机内参、相对于名义旋转的修正与相机中心在 LiDAR 坐标系的位置。[RQA 流程](rqa.md)
3. 从经过同步检查的原始帧清单选取条目。每行记录 `frame_uid`、`sequence`、`scene`、`place`、`split`、`radar_index`、`camera_index`、`lidar_index` 和 `sync`。同步信息提供秒为单位的 `radar_time`、`camera_time`、`lidar_time` 与毫秒为单位的 `lidar_gap_ms`。若某帧无匹配的 LiDAR，令 `lidar_index`、`lidar_time` 和间隔为 null。

```bash
python -m radarinstruct.data_construction.grt_instructions.annotate_instances \
  --config configs/grt/instances.json --manifest aligned_frames.jsonl --worker 0
```

输出位于 `<annotation_root>/frames/<frame_uid 前两字符>/<frame_uid>/`。其中的 `masks.npz`、`facts.json` 可用于生成指令，`native_masks.npz` 和 `surface_points.npz` 分别保留原分辨率实例掩码和 LiDAR 投影点索引。恢复同一批次时使用相同的清单、模型和标定。多个 worker 应使用互不重叠的清单。
