# GRT 批量构建与八类任务抽样

这里的三个工具分别处理不同版本的输入。若手头只有逐帧的语义图、预测图和可选的实例证据，可以从[逐帧指令生成](grt.md)开始。

## 从已计算的 GRT 候选池构建指令

将 `configs/grt/from_pool.json` 复制到本地并填写数据路径和抽样参数。示例用 `null` 标出需要赋值的字段。

| 字段 | 输入 |
| --- | --- |
| `root` | IQ-1M 原始数据根目录 |
| `pool` | 已计算的 GRT 候选池，含 `inventory.json` 与每个序列的 `sequences/*.h5`，提供帧索引、预测、逐类指标与筛选标记 |
| `source_rqa` | 上游标注目录，含 `config/build.json` 及 `frames/<前两位>/<frame_uid>/` 下的实例事实和掩码 |
| `source_distance_index`、`source_rqa_index` | 距离与问答审核 SQLite 索引。构建器读取已审核或排除的记录 |
| `grt_reviews` | 可选的 GRT 帧审核数据库路径 |
| `output` | 构建目录，放在原始数据目录之外 |
| `seed` | 用于同分候选排序、组合题和选项排序的整数种子 |
| `per_task_limit` | 各启用划分的每个子任务可入选题数，填非负整数 |
| `minimum_frame_gap_s`、`known_bad_frame_buffer_s` | 抽取相邻帧的最小时间间隔、剔除已知坏帧的前后时间窗口，单位为秒。需要分划分设置间隔时可增加 `minimum_frame_gap_s_by_split` |
| `max_instructions_per_frame`、`max_semantic_combinations`、`max_relation_instances` | 每帧可入选指令数、可尝试的多类组合数、生成扩展空间关系时允许的实例数。各自填非负整数，0 表示该项不限 |
| `evaluation_test_places` | 从来源 benchmark 单独划入 test 的地点，按场景列出。不作此拆分时填 `{}` |

```sh
python -m radarinstruct.data_construction.grt_instructions.build \
  --config configs/grt/from_pool.json
```

构建器冻结来源索引、按时间间隔筛帧、生成候选指令，并按任务抽样和检查跨划分重复。它写出各划分的 Arrow IPC 流、Parquet 清单和逐帧审核证据。这个配置保留早期协议的 11 个候选子任务。八类任务的逐帧入口和 QA2 抽样器采用后续任务范围。

## 为已有 V4 数据重建距离选择题

`scripts/rebuild_distance_qa_options.py` 接受已校验的 V4 数据目录。需要其交付与核验 JSON、逐帧清单、选中指令清单、三个 Arrow 流及原始雷达序列的 `radar/radar.json`。编辑配置中的 `source_dataset` 和 `output`，并将 `seed` 设为自行选择的整数，以确定等价选择题候选的顺序。如原始数据已迁移，可另加 `iq_root` 指向新位置。

```sh
python scripts/rebuild_distance_qa_options.py --config configs/grt/distance_options.json
```

工具在每个划分内按真实距离组题，检查选项的数值间隔与雷达量程，记录每组正确答案的位置分布。它在新目录写出修订后的 Arrow 和校验结果。原目录保留作审计来源。

## 从 QA2 父集抽取八类任务

父集须为已核验的 QA2 版本，包含成对的最近与最远实例题、`delivery.json`、`verification.json`、`dataset_report.json`、三个 Arrow 流和 `manifests/`。工具检查父集版本和校验和。

将抽样策略模板复制到工作目录并填写。[抽样策略模板](../configs/grt/subset_sampling.json)

| 字段 | 含义 |
| --- | --- |
| `existence_positive_fraction` | 存在性题的目标正例比例，取 0 到 1。算法保留 A、B 字母等量，并在可用样本范围内尽量接近目标。 |
| `distance_bin_edges_m` | 距离分层边界，单位为米，按严格递增顺序填写正数。空数组表示全部距离归为一层。 |
| `distance_stratum_weights` | 分别给类、场景、地点、序列和距离区间设置非负权重。保留完整距离题组时，各层对选样的影响取决于这些权重。 |

按照本次抽样设计设置训练集每题型配额、基准集每题型配额和整数种子。两项配额都须为正的四的倍数，以便完整保留距离四选项题组和最近、最远题对。验证集保留父集对应八种题型的所有条目。

```sh
python scripts/build_grt_qa2_8tasks.py \
  --source data/qa2-nearest-farthest --output work/eight-tasks \
  --train-per-task "$TRAIN_PER_TASK" --benchmark-per-task "$BENCHMARK_PER_TASK" \
  --seed "$SAMPLING_SEED" --sampling-policy work/settings/grt/subset_sampling.json
```

添加 `--plan-only` 可先写出抽样清单和审计报告。用相同来源、配额、种子和策略继续导出时，工具复用已有清单。改变抽样参数时应使用新的输出目录。完整导出包含 `train.arrow`、`val.arrow`、`benchmark.arrow` 和 `verification.json`。验证文件行内的 `split` 为 `test`。
