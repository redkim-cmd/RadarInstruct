# 从 IQ-1M 生成雷达问答与分割标注

RQA 流程从同步的 I/Q、相机图像、语义标签和 LiDAR 点云生成中文问答与分割指令。已有审核距离库时，可以直接从「生成和验证 RQA」开始。所有示例均从仓库根目录运行，使用同一个工作目录解析配置中的相对路径。

## 配置和输入

| 配置 | 主要设置 | 默认输出 |
| --- | --- | --- |
| `configs/rqa/inventory.json` | IQ-1M 根目录、地点划分、同步时间窗口 | `work/inventory` |
| `configs/rqa/distance.json` | 标定文件、模型目录、抽样帧数、并行数、距离审核端口 | `work/distance` |
| `configs/rqa/rqa.json` | 距离库及其 SQLite 索引、划分配额、允许的模板、审核模型目录 | `work/rqa` |

1. 按 IQ-1M 原始布局放置数据，例如 `data/iq1m/raw/<场景>/<序列>/radar`。代码还读取同一序列下的 `_camera`、`lidar`、`_radar`、`_lidar`。小批量运行时，把 `target_frames` 调整为通过同步检查的可用帧数以内。在配置中按地点分离 train、val 和 benchmark。
2. 为原生实例标注准备支持 BF16 的 CUDA 环境、PyTorch、torchvision、Ultralytics 和官方 SAM 2 软件包。SAM 2 的 Python 导入名为 `sam2`，需包含配置 `configs/sam2.1/sam2.1_hiera_s.yaml`。将 `yolo11x.pt` 和 `sam2.1_hiera_small.pt` 放入 `models_root`，默认 `models/`。基础数组、图像与几何处理使用 NumPy、Pillow、OpenCV、SciPy。[YOLO11 模型](https://docs.ultralytics.com/models/yolo11/) · [SAM 2 安装与检查点](https://github.com/facebookresearch/sam2)
3. 将经验证的相机与 LiDAR 外参 JSON 路径写入 `distance.json` 的 `calibration_path`。几何模块使用原始 1920×1080 鱼眼图像，读取 `rotation_delta_from_nominal_rotvec_deg`、`camera_centre_in_os_sensor_m` 和 `camera_intrinsics`。后者含 `fx`、`fy`、`cx`、`cy` 和四项 OpenCV 鱼眼畸变系数 `k`。也可用仓库的 `calibrate_camera_lidar` 模块，以实测内参和互斥的 `fit`、`validation` 序列运行 `prepare`、`fit`、`validate`，最后取得 `camera_lidar_extrinsics.json`。
4. 视觉筛查与自动内容审核使用本地视觉语言模型、Transformers、Accelerate 和 PyTorch。方位与距离审核的证据图使用 Matplotlib。基线审核器使用 `Qwen3VLProcessor` 和分片模型权重目录，包含 `config.json`、`model.safetensors.index.json`、权重分片与处理器文件。将适配模型的本地目录填入 `judge_model`，示例使用 `models/qwen-vl`。需要 vLLM 推理时再安装 vLLM。[Qwen3.5-27B 模型卡](https://huggingface.co/Qwen/Qwen3.5-27B)

## 填写本次运行的抽样设置

复制配置模板，在副本中填写本次运行的路径及选择条件。程序会在相应阶段检查必填的数值或映射，报告缺失字段。解析配置内的相对路径时，以启动命令所在目录为基准。

```sh
mkdir -p work/settings/rqa
cp configs/rqa/*.json work/settings/rqa/
```

| 配置 | 需要填写的抽样字段 |
| --- | --- |
| `inventory.json` | `sample_hz` 为正数。`seed` 为非负整数。`splits` 按划分和场景列出本次使用的地点名，`quarantine` 可列出需跳过的序列。`pilot_frames_by_scene` 给出各场景的训练试选帧数，填空对象可关闭。`semantic_checks_per_sequence` 是每个序列抽查语义解码的帧数。 |
| `distance.json` | `target_frames` 为从同步清单中选出的总帧数。`bootstrap_sequences_per_scene` 是每个场景优先呈现的已标注序列数。`screen_pilot_per_sequence` 是每个序列追加至筛查试选清单的帧数。上述两个附加清单数量可填零。`verification_control_fraction` 是对照帧入选概率，闭区间为零到一。`verification_seed` 控制该抽样，`verification_neighbor_frames` 控制疑似帧两侧各取多少邻帧。`verification_full_scenes` 列出所有帧均需复核的场景，可填空数组。已有试选帧清单可通过 `screen_prior_manifest` 传入。 |
| `rqa.json` | `seed` 控制候选题排序与可选模型审核的随机种子。`max_per_frame` 是每帧最终指令上限。`max_candidates_per_template` 限制同帧同模板保留的候选数，`max_relation_instances` 控制参与组合关系题枚举的最大实例数。`existence_positive_fraction` 指定存在性题中肯定回答的目标比例。`quota` 为每个划分、每个子任务指定非负整数，零表示跳过该组合。 |

标定流程也从命令行接收抽样设置。`calibrate_camera_lidar prepare` 接收 `--max-frames-per-sequence`、`--max-intensity-points`、`--max-geometry-points`、`--max-cloud-points` 和 `--seed`。`fit` 接收 `--seed`、`--starts` 和可选的叠图数量 `--preview-frames`。各子命令的 `--help` 列出输入文件和数值要求。

## 同步帧与距离候选

以下命令在一个 shell 会话内依次运行。配置示例用单个 GPU worker。多个 worker 时，分别处理从 0 到 `workers - 1` 的分片，使用各自的 `--device`，并对每个分片运行距离重算。

```sh
rqa=radarinstruct.data_construction.rqa
dc=work/settings/rqa/distance.json
qc=work/settings/rqa/rqa.json

python -m "$rqa.inventory" --config work/settings/rqa/inventory.json
python -m "$rqa.build_distance_candidates" prepare --config "$dc"
python -m "$rqa.build_distance_candidates" worker --config "$dc" --worker 0 --device cuda:0
python -m "$rqa.relabel_distance_candidates" --config "$dc" --worker 0
```

`inventory` 将流长度、时间戳和索引检查结果写入 `reports/inventory.json`，并将按所设频率同步的候选写入 `manifests/candidates.jsonl`。候选构建器将原始分辨率的实例 mask、语义图、RGB 与帧级元数据写入 `work/distance/frames/`。重算步骤生成 `automatic_distances_v3.json` 和 `automatic_points_v3.npz`。检查 `work/distance/reports/` 内 worker 的 `failed`、`not_ready` 计数后再继续。

如需检查或修订点归属、距离和 mask，可启动距离审核服务。在浏览器访问终端打印的回环地址，默认端口为 8766。人工决策按修订版本保存在 `annotations/` 中。

```sh
python -m "$rqa.distance_review_server" --config "$dc"
```

## 排除间接观测

此阶段筛查只在玻璃、反射或图像媒介中出现的行人和车辆。先检查整帧，再验证具体目标，最后核对局部图像证据。下面沿用同一份距离配置以及同一个本地模型目录。若已有完整审核库，可沿用其中已激活的两份清单 `manifests/candidates_eligible.jsonl`、`manifests/frame_exclusions_current.jsonl`。

```sh
screen=work/screen
vl=models/qwen-vl
python -m "$rqa.filter_indirect_observations" prepare --config "$dc" --output "$screen"
python -m "$rqa.filter_indirect_observations" worker --config "$dc" --output "$screen/screen" \
  --manifest "$screen/screen_manifest.jsonl" --model "$vl"
python -m "$rqa.publish_frame_exclusions" prepare-verify --config "$dc" --output "$screen"
python -m "$rqa.verify_indirect_observations" --config "$dc" --output "$screen/verify" \
  --manifest "$screen/verify_manifest.jsonl" --model "$vl"
python -m "$rqa.publish_frame_exclusions" prepare-check --config "$dc" --output "$screen" --verify-dir "$screen/verify"
python -m "$rqa.check_indirect_evidence" --config "$dc" --output "$screen/check" \
  --manifest "$screen/check_manifest.jsonl" --model "$vl"
python -m "$rqa.publish_frame_exclusions" build --config "$dc" --output "$screen" \
  --verify-dir "$screen/verify" --check-dir "$screen/check" > "$screen/release.json"
```

最后一步将有效清单目录写入 `release.json`。激活操作核对证据、更新有效帧与排除清单的符号链接，并恢复本地审核索引。

```sh
release=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["release"])' "$screen/release.json")
python -m "$rqa.publish_frame_exclusions" activate --config "$dc" --output "$screen" --release "$release"
```

## 生成和验证 RQA

生成器保存来源索引的快照，为每个候选指令记录可执行选择条件、引用的实例及来源标识。基础模板覆盖存在性、方向、距离、语义分割、指代表达和多目标推理。若要在一次新构建中加入扩展关系族，可在 `allowed_templates` 中增加 R09 至 R16。切换来源、模板或配额时，使用新的 `output` 和 `index_path`。

```sh
python -m "$rqa.build_rqa_v2" build --config "$qc" --workers 1
python -m "$rqa.validate_rqa_v2" --config "$qc"
```

读取 `work/rqa/annotations/draft_{base_train,reason_train,val,benchmark}.jsonl` 查看草稿。`reports/generation.json` 给出实际数量和配额差额。`reports/validation.json` 会核对实例与问句的选择条件、160×160 答案 mask、帧和地点的划分以及输入文件哈希。

## 审核及 Arrow 导出

可选的自动审核先生成证据包，再按分片推理，`--workers 1` 会处理全部证据。准备后应查看 `work/rqa/judge/evidence_errors.json`。人工审核可独立启动，默认在回环端口 8768 提供问答、mask 修订和审核操作。

```sh
python -m "$rqa.judge_rqa_v2" prepare --config "$qc" --workers 1
python -m "$rqa.judge_rqa_v2" infer --config "$qc" --engine transformers --workers 1 --worker 0
python -m "$rqa.rqa_review_server_v2" --config "$qc"
```

在 `rqa.json` 中填写导出专用的 `export_stratification.distance_edges_m` 和 `export_stratification.target_count_overflow`。前者是严格递增的非负米数数组，至少需要一个边界，距离按左闭右开的区间分组，两端超出部分各为一组。后者是正整数，指定从多少个目标起合并为一组，此前各目标数量单独成组。无实例的语义分割单列。运行时选择的分层参数写入 `selection_report.json`；在写出 Arrow 前，可用 `--stage reselect` 在同一审核快照上重新分层选样。

将本次抽样种子和训练、benchmark 的每子任务上限分别写入 shell 变量 `export_seed`、`train_quota`、`benchmark_quota`。安装 PyArrow 后，以下命令从当前有效审核结果中选样，写出两个 Arrow IPC 流并校验。首次导出的目标目录应当尚未创建。训练和 benchmark 按子任务配额抽取，验证集保留所有通过样本。最近的人工决定优先于自动审核结果。每条 Arrow 记录含原始 I/Q、文本、相应的标签与测量有效性字段。

```sh
python -m "$rqa.export_approved_arrow_v1" --config "$qc" --destination work/approved-arrow --stage all \
  --seed "${export_seed:?Set export_seed}" --train-quota "${train_quota:?Set train_quota}" \
  --benchmark-quota "${benchmark_quota:?Set benchmark_quota}"
python -m "$rqa.read_rqa_arrow_v1" work/approved-arrow/train_validation.arrow
```

距离数值表示 LiDAR 扫描时刻可见表面点到假定雷达中心的距离中位数。内容审核与时间同步核验分别记录，`distance_at_radar_time_valid` 和 `numeric_rqa_export_enabled` 随数据保留。需要雷达时刻数值真值的下游任务应依据这两个字段筛选。
