# RadarInstruct 数据集标注工具

本仓库提供 RadarInstruct 在 IQ-1M 上构建问答和分割标注的代码。输入包括同步的雷达 IQ、相机语义图，以及实例任务所需的掩码和 LiDAR 距离证据。输出包括中文指令、答案、分割掩码和可回查的标注依据。

| 从哪里开始 | 可以得到什么 | 使用说明 |
| --- | --- | --- |
| 有 IQ-1M 原始序列，需要构建和审核标注 | 按频率抽取同步帧、按序列分配距离候选、抽取复核帧，以及把已审核记录按子任务配额导出为 Arrow | [IQ-1M 基础标注与审核](docs/rqa.md) |
| 有相机语义图和 GRT 预测，需要生成指令 | 存在性、方向和距离问答，单类和多类语义分割，方向和距离指代分割，以及最近或最远实例推理分割 | [八类指令生成](docs/grt.md) |
| 有已归档的 GRT 候选池或 QA2 数据集 | 从候选池生成 Arrow，重建距离选择题选项，或按指定配额抽取八类任务子集 | [批量构建与抽样](docs/arrow.md) |

抽样前，在配置副本中填写本次使用的频率、数量、分层条件和随机种子。配置模板用 `null` 标记待填项。八类任务子集另外通过命令行接收训练集和基准集的每题型配额、种子及抽样策略文件。[原始帧抽样配置](configs/rqa/inventory.json) · [八类任务抽样策略模板](configs/grt/subset_sampling.json)

## 安装

在 Linux 或 macOS 上使用 Python 3.11 或更高版本。从仓库根目录运行命令，示例中的相对路径均从此处解析。

```sh
git clone https://github.com/redkim-cmd/RadarInstruct.git
cd RadarInstruct
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
```

实例自动提取和视觉模型审核需要另外安装模型依赖并准备权重，详见基础标注指南。已有帧证据时，可直接使用 CPU 生成指令。

## 生成一批标注

按八类指令指南准备帧清单。每行描述一个帧，引用其语义图、预测图及可选的实例证据。运行前设置抽样种子 `SEED` 和每帧语义组合上限 `MAX_SEMANTIC_COMBINATIONS`。命令将指令写入 `work/labels/instructions.jsonl`，并在同一目录写入对应的 PNG 掩码和逐帧证据。

```sh
python -m radarinstruct.data_construction.grt_instructions \
  --manifest data/frames.jsonl --output work/labels \
  --seed "$SEED" --max-semantic-combinations "$MAX_SEMANTIC_COMBINATIONS"
```

无需原始数据也可运行回归测试。测试用临时生成的数据检查完整的八类指令、掩码与目标实例的对应关系、审核操作和抽样配额。

```sh
python -m pytest -q
# 审核界面的点选与框选测试需要 Node.js
node --test tests/test_distance_review_selection.cjs
```

## 数据来源与许可

GRT 标注流程用预测图筛选候选，使用相机或实例参考掩码生成目标。距离标签表示近同步 LiDAR 扫描中可见表面的距离估计。

标注代码采用 MIT 许可证。原始数据从 IQ-1M 项目获取，GRT、YOLO、SAM 2 和 Qwen 的软件与权重从各自的发布渠道获取，使用时遵循相应的许可。[MIT 许可证](LICENSE) · [IQ-1M 数据与格式](https://radarml.github.io/red-rover/iq1m/)
