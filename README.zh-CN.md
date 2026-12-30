# TCECH 中文说明

[English](README.md) · [模型与公式](docs/model.md) · [数据格式](docs/data.md) · [CH-Agent](docs/agent.md) · [评估指标](docs/evaluation.md)

TCECH 根据学习者的历史提交和下一道题的编号，预测下一次提交能否通过。模型为同一段编程行为保留多种可能的解释，分别估计通过概率，再按各解释的权重求和。判题结果公布后，模型根据各解释对该结果的预测更新权重。

本仓库依据论文方法用 PyTorch 重新实现。本版本单独编写了提示词，并在[模型文档](docs/model.md)中列出了所用的默认参数。仓库未提供原始训练工程、原实验提示词、数据划分清单、模型权重、逐次预测日志或专家标注。核对论文报告的分数还需要相应的实验记录。

## 安装与测试

使用 Python 3.10 或更高版本，在仓库根目录运行以下命令。每次运行请指定新目录或空目录。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

## 完整训练演示

```sh
python -m tcech demo --out runs/demo
python -m tcech predict --checkpoint runs/demo/run/seed-42/model.pt \
  --history runs/demo/history.jsonl --problem format
```

`demo` 在本地生成 8 条合成学习轨迹，用其中 6 条训练两轮，在另 2 条上评估，然后重新加载模型做一次预测。演示采用规则检索和特征哈希，无需 GPU、网络或 API 密钥。演示预测和报告标有 `includes_synthetic_demo: true`，绘图脚本也会在图中标出数据来源，分数仅反映这组示例的表现。

## 使用 Project CodeNet 训练

按语言分别处理 [Project CodeNet](https://github.com/IBM/Project_CodeNet) 中的 AIZU 提交记录。下例使用 C，也可选择 Java、Python 或 JavaScript。已有[符合格式的 JSONL](docs/data.md) 时可跳过转换。

```sh
python -m pip install -e '.[ast,encoders,plots]'
python -m tcech.codenet --root /path/to/Project_CodeNet --language C \
  --output data/aizu_c.jsonl
```

每名学习者至少需要两次提交。默认按学习者留出 20% 作为测试集，人数向上取整。使用已有划分时，将下方的 `--data data/aizu_c.jsonl` 换成 `--data train.jsonl --test-data test.jsonl`。训练集和测试集的学习者编号、提交编号均不得重叠。构建假设库和题号词表只使用训练集。

### 语言模型检索与本地编码器

论文中的 CH-Agent 使用冻结的语言模型归纳、合并和检索假设。以下命令显式开启这一模式。请按 [CH-Agent 说明](docs/agent.md) 设置接口地址和密钥。两个编码器目录均需包含分词器、配置文件和 safetensors 权重。

**数据使用。** 此模式会将学生代码、反馈和题目信息发送给指定接口。使用前请确认数据授权范围和调用费用。密钥、提交记录、缓存、模型权重和预测日志应保存在受控环境中。

```sh
python -m tcech prepare --data data/aizu_c.jsonl --out cache/c-llm \
  --parser tree_sitter --agent llm --llm gpt-4o-mini \
  --code-model /path/to/code-encoder --text-model /path/to/text-encoder
python -m tcech train --cache cache/c-llm --out runs/c-llm \
  --epochs 5 --batch-size 4 --seeds 42,43,44,45,46
```

### 离线规则检索

离线模式根据训练数据中出现的线索启用预设规则，默认使用特征哈希，全程不调用外部接口。报告结果时请将这一配置与语言模型配置分开列出。

```sh
python -m tcech prepare --data data/aizu_c.jsonl --out cache/c-offline \
  --parser tree_sitter --agent offline
python -m tcech train --cache cache/c-offline --out runs/c-offline \
  --epochs 5 --batch-size 4 --seeds 42,43,44,45,46
```

上面的随机种子、训练轮数和批大小均为示例。做消融实验时，在 `train` 中用 `--variant` 选择 `full`、`no_validation`、`no_process` 或 `id_only`。各组复用同一缓存和种子列表，分别指定输出目录。具体差异见[模型配置](docs/model.md)。如需分析指定规模的子样本，在准备数据时使用 `--sample-test N` 并保存抽样清单。

## 评估与预测

每个种子目录包含模型权重 `model.pt`、训练记录 `train.json`、逐次预测 `predictions.jsonl` 和指标 `metrics.json`。运行目录下的 `config.json` 记录训练参数，`summary.json` 汇总各指标在有效种子上的均值和样本标准差。

```sh
python -m tcech evaluate --predictions runs/c-llm/seed-42/predictions.jsonl
python scripts/plot_results.py --metrics runs/c-llm/seed-42/metrics.json \
  --out runs/c-llm/plots --label AIZU_C
```

评估专家一致性时，另行提供[专家标注文件](docs/evaluation.md)，将专家认可的解释对应到当前假设库的编号。缺少标注时，程序返回 `expert: null`。计算公式（19）时，需用 `--hc-threshold` 指定评估前确定的置信度阈值。

```sh
python -m tcech evaluate --predictions runs/c-llm/seed-42/predictions.jsonl \
  --annotations data/c_annotations.jsonl --output runs/c-llm/expert.json
```

实时预测只需提供一名学习者截至当前的历史和目标题号。使用上面的语言模型配置时，另加 `--allow-llm` 和训练时使用的 `--code-model` 路径。实时预测会再次检索。比较模型时，复用已生成的缓存可固定候选集合。

## 图 7 的数值验算

`python -m tcech cases` 使用图 7 中经过舍入的概率和两个案例的通过判定，重新计算贝叶斯更新。其余候选合并为 “Others”，因此熵值仅对应图中的四组。这个命令独立于模型推理，无需加载权重。

[check_edits.py](scripts/check_edits.py) 可用另行提供的六份提交源码和 `submissions.csv` 核对代码修改与判题记录。要把这些修改与模型输出的概率对应起来，还需要原始逐次预测日志。
