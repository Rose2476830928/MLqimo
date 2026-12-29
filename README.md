# MLqimo · 本地诗词续写与对联生成

[本地操作指南](docs/local-workflow.md) · [Word 报告](drafts/course-report-local01.docx) · [在线阅读](drafts/course-report-local01.md) · [汇总指标](results/06-local/metrics.json) · [Issue #8](https://github.com/Rose2476830928/MLqimo/issues/8)

阶段 06 已在本机 CPU 上训练和评估。测试集诗词 BLEU-4 为 B0 0.39330、GRU 0.00000，对联 BLEU-2 为 B0 2.99762、GRU 1.87745。孟子 T5 已拉取并运行 32/8 小样，未参与正式排名。实验分支保留源代码及汇总结果。原始数据与权重不上库。

~~~powershell
# 从工作区根目录读取已有 local01
.\.venv\Scripts\python.exe code\run_local.py summary
.\.venv\Scripts\python.exe code\run_local.py report
~~~

## 早期分支的可选 GPU 流程

[在 Colab 打开](https://colab.research.google.com/github/Rose2476830928/MLqimo/blob/exp/03-t5-poetry/notebooks/colab_baseline.ipynb) · [Notebook 源文件](notebooks/colab_baseline.ipynb) · [训练与恢复](docs/workflow.md) · [课程文献与设计](docs/frontier.md) · [协作规则](AGENTS.md)

1. 选择托管 GPU，允许笔记本读取已有的 GITHUB_TOKEN。运行 1–7，检查 6,806 / 837 / 824、三库来源和 1 → 4 步恢复，查看 8 条小样的验证汇总。
2. 确认数据、样例与容量后，第 8 格将 START_FULL 改为 True，执行 8–9。不存在 stable 时会创建指向已验收提交的 stable。全量从预训练基座重新训练 3 轮，验证损失选模。
3. 会话回收后保留 SERIES 编号，重新执行 1–7 和所需的 8–9。第 10 格仅在确认公开汇总时手动开启。默认不评分测试集、不推送指标。

该旧版 GPU 流程仅含诗词任务的 B0 字符对照和 T5。原数据包只读，输出进入 Drive 的 MLqimo/runs_v3，不动旧实验。真实云端结果待用户执行。
