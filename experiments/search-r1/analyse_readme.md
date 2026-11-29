# analyse.py 使用说明

`analyse.py` 用于读取 Search-R1 的评测结果，并绘制 **Macro EM** 和 **Format Rate** 对比图。

## 使用方式

在仓库根目录运行：

```bash
# 默认绘制 Zhihu checkpoint 对比图
uv run python experiments/search-r1/analyse.py

# 绘制旧 DeepSeek Evidence 实验的 Base / Step 20 对比图
uv run python experiments/search-r1/analyse.py --preset deepseek

# 绘制 DeepSeek 官方 Search API 的 Base / Step 20 对比图
uv run python experiments/search-r1/analyse.py --preset deepseek-api
```

查看完整参数：

```bash
uv run python experiments/search-r1/analyse.py --help
```

## 输入与输出

默认从 `experiments/search-r1/eval_result/` 读取文件。每个 JSONL 文件需要包含 `type=summary` 记录，脚本使用其中最后一个 summary 的 `metrics.em/macro` 和 `metrics.format/rate`。

| preset | 需要的评测文件 | 默认输出 |
| --- | --- | --- |
| `zhihu`（默认） | `eval_results.jsonl`、`eval_results_rl_step_{20,50,100,150,200}.jsonl` | `eval_result/checkpoint_em_format.png` |
| `deepseek` | `eval_results_base_deepseek_search.jsonl`、`eval_results_rl_step_20_deepseek_search.jsonl` | `images/deepseek_checkpoint_em_format.png` |
| `deepseek-api` | `eval_results_base_deepseek_api.jsonl`、`eval_results_rl_step_20_deepseek_api.jsonl` | `images/deepseek_api_base_vs_step20.png` |

上表输出路径均相对于 `experiments/search-r1/`。`deepseek` 和 `deepseek-api` 会检查两次评测是否均为固定 70 题，以及搜索后端和搜索配置是否一致。

## 当前 DeepSeek API 评测结果

当前 `deepseek-api` preset 对比 Base 和 Step 20，两次评测均使用固定 70 题和相同的 DeepSeek Search 配置：

| 模型 / Checkpoint | Macro EM | Format Rate |
| --- | ---: | ---: |
| Base | 40.00% | 82.86% |
| Step 20 | 42.86% | 87.14% |
| **变化** | **+2.86 pp** | **+4.29 pp** |

运行以下命令即可重新生成对比图：

```bash
uv run python experiments/search-r1/analyse.py --preset deepseek-api
```

生成图片：[`images/deepseek_api_base_vs_step20.png`](./images/deepseek_api_base_vs_step20.png)。

## 常用参数

```bash
uv run python experiments/search-r1/analyse.py \
    --preset deepseek-api \
    --result-dir /path/to/eval_result \
    --output /path/to/result.png \
    --dpi 300 \
    --show
```

- `--preset`：选择评测组合，可选 `zhihu`、`deepseek`、`deepseek-api`。
- `--result-dir`：指定评测 JSONL 所在目录。
- `--output`：自定义图片路径，父目录不存在时会自动创建。
- `--dpi`：图片分辨率，默认 `300`。
- `--show`：保存图片后打开交互式预览，需要图形界面环境。
