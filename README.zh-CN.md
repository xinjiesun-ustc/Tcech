# TCECH 中文使用说明

这套 Python 代码根据论文修订稿重新实现了从提交历史到假设更新的流程。可以先在本地验证公式、训练和预测，再换成自己的 AIZU 数据。原始训练工程、实验权重、逐次预测日志和专家标注没有随包提供。三份提示词是按论文描述重新编写的，无法据此认定历史实验使用了相同的提示词或参数。

## 1. 先在本机跑通

在解压后的 `Tcech` 目录打开终端，使用 Python 3.10 或更高版本。以下命令适用于 macOS 和 Linux。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m tcech demo --out runs/demo
python -m tcech cases
python -m unittest discover -s tests -v
```

安装后，示例不需要联网、API 密钥或 GPU。`demo` 用 8 条合成的学习者轨迹检查训练、保存、评估和预测。重复运行时，请改用空目录。可选组件未安装时，对应测试会跳过。

`cases` 使用图 7 已展示的四组舍入数值进行贝叶斯更新。案例一的首位从 h₁ 变为 h₂，更新后为 0.581。案例二的首位从 h₁ 变为 h₃，更新后为 0.540。图中其余候选合并为 Others，因此这里的熵只适用于显示的四组。

如持有两个案例的原始提交压缩包，可以另行核对其中的 6 份源码、相邻提交顺序、判题记录和关键代码变化。程序只读取文件，绝不运行学生提交的代码。

```sh
python -m pip install -e '.[ast]'
python scripts/check_edits.py --archive /path/to/cases.zip --parser tree_sitter
```

该脚本要求压缩包含原格式的 `submissions.csv` 和对应源文件。核实代码修改无法证明图 7 的概率来自这两条轨迹，建立这种对应关系还需要逐样本预测记录。

## 2. 训练自己的数据

每个数据集单独处理。下例选择 C，也可换为 Java、Python 或 JavaScript。若已有规范化 JSONL 文件，可以跳过第一步数据转换。请参照[字段和筛选规则](docs/data.md)。

```sh
python -m pip install -e '.[ast,encoders,plots]'
python -m tcech.codenet --root /path/to/Project_CodeNet --language C --output data/c.jsonl
python -m tcech prepare --data data/c.jsonl --parser tree_sitter --out cache/c
python -m tcech train --cache cache/c --out runs/c --seeds 42,43,44,45,46 --epochs 5 --batch-size 4
```

- 有原划分时，准备数据可指定 `--data train.jsonl --test-data test.jsonl`。默认按学习者随机留出约 20%，整条历史放在同一集合，同一题目允许不同学习者作答。已知目标题号进入预测器。未知题号用零向量，并记录 `known_problem=false`。
- 建库和题号词表只使用训练学习者。每步检索只读取当前已经发生的提交。下一次的代码和反馈不能参与当前预测。实际结果揭晓后，程序更新解释权重，再把更新信息传到下一步。
- 默认离线流程使用规则检索和特征哈希，适合验证程序。使用论文描述中的语言模型、预训练代码与文本编码器时，按下面的配置重新生成缓存。务必先核准数据权限和接口费用。
- 每个种子的训练预算相同。示例种子、轮数、隐藏层宽度、证据权重实现和划分种子均为参考配置。[公式与实现对照](docs/model.md)列出了具体选择，原稿没有给出的设置不能当作原实验参数。

## 3. 切换到 LLM 和预训练编码器

先检查[假设归纳](tcech/prompts/induce.txt)、[语义合并](tcech/prompts/canonicalize.txt)和[候选检索](tcech/prompts/retrieve.txt)三份提示词。接口和环境变量见 [CH-Agent 说明](docs/agent.md)。请勿把密钥写入项目文件。

```sh
python -m tcech prepare --data data/c.jsonl --out cache/c-llm \
  --parser tree_sitter --agent llm --llm gpt-4o-mini \
  --code-model /path/to/code-encoder --text-model /path/to/text-encoder
python -m tcech train --cache cache/c-llm --out runs/c-llm --seeds 42,43,44,45,46
```

两个模型目录均须包含本地可读取的分词器、配置和 safetensors 权重。聊天接口会接收代码、历史反馈、题目信息及变化摘要。长轨迹需要足够大的上下文窗口。每步检索都可能产生费用。准备好缓存后，多次训练和评估不会重复调用接口。

如需限制测试人数，准备数据时增加 `--sample-test N`。论文的 GPT-4o 子样本设置为 JavaScript 50 人，其他语言每种 100 人。该选项不用于全测试集比较。即使人数相同，缺少原抽样清单也不能保证选中同一批人。

## 4. 看预测和评估结果

一次离线预测只需要单个学习者截至当前的历史和目标题号。

```sh
python -m tcech predict --checkpoint runs/demo/run/seed-42/model.pt \
  --history runs/demo/history.jsonl --problem format
```

使用 LLM 训练配置时，另加 `--allow-llm` 和原 `--code-model` 目录。程序会重做各步检索，结果可能受接口变化影响。精确比较模型应复用已保存的缓存。

| 输出字段 | 含义 |
| --- | --- |
| `prior` | 本次判题结果揭晓前的候选权重 πₜ |
| `conditional_pass` | 在每个候选解释下的通过概率 |
| `p_pass` | 对全部候选加权得到的通过概率 |
| `expected_gain` | 观察结果前的预期信息增益 Dₜ |
| `posterior` | 观察结果后对同一组候选的更新权重 |
| `observed_reduction` | 更新前的熵减去更新后的熵，单个样本可以为负 |
| `latest_evidence` | 每个候选最近引用的历史提交编号 |

实时预测还没有后续判题结果，因此只返回预测阶段可用的字段。完整逐步结果见 `runs/c/seed-42/predictions.jsonl`。跨种子的结果见 `runs/c/summary.json`。

专家标注仅用于评估。按[标注格式](docs/evaluation.md)将每位专家认可的解释映射到当前假设库 ID，和预测记录按学习者及目标提交编号匹配。

```sh
python -m tcech evaluate --predictions runs/c/seed-42/predictions.jsonl \
  --annotations data/c_annotations.jsonl --output runs/c/expert.json
python scripts/plot_results.py --metrics runs/c/expert.json --out runs/c/plots --label AIZU_C
```

有标注时，报告包括模糊性分组、Top-1 一致率、Top-3 覆盖率、专家支持概率质量、更新前后变化及信息增益分组。高置信度错误率需要在计算前明确 `--hc-threshold`。未给出阈值或分母为零时，结果留空。`--variant no_process`、`--variant no_validation` 和 `--variant id_only` 支持三种对照。最后一项保留同一候选库与检索结果，只去掉语义向量，解读范围见[对照配置](docs/model.md)。

**公开前请核查数据权限。** 本地缓存、评估记录和模型文件可能含有敏感信息。源码包不包含学生提交、专家原始记录、实验权重或密钥。
