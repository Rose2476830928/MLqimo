# 本地训练、断点恢复与结果复核

阶段 06 的核心模型是从随机权重训练的字符级 GRU。孟子 T5 是可选的小样微调。已完成的实验编号为 local01。查看 [课程报告](../drafts/course-report-local01.md)、[Word 版](../drafts/course-report-local01.docx)、[汇总指标](../results/06-local/metrics.json)、[预先固定的方案](local-plan.md) 和 [阶段记录](https://github.com/Rose2476830928/MLqimo/issues/8)。

## 一、已有本地工作区

在 PowerShell 中进入包含 code、accepted、runs、models 和 .venv 的目录。本机这次使用 D:\workspace\MLqimo_local。先核对 code 的分支是 exp/06-local-workflow。下面的命令只同步该分支、复核已有输出并导出报告，不会重新训练。

~~~powershell
Set-Location -LiteralPath 'D:\workspace\MLqimo_local'
git -C code status --short --branch
git -C code pull --ff-only origin exp/06-local-workflow
if ($LASTEXITCODE -ne 0) { throw '同步失败，请检查网络及本地改动，保留原文件。' }
$py = '.\.venv\Scripts\python.exe'
& $py code\run_local.py summary
& $py code\run_local.py verify
if ($LASTEXITCODE -ne 0) { throw '复核失败，请查看 runs\local01\verify.log。' }
& $py code\run_local.py report
~~~

- 本次复核已得到 20 组指标一致、12 份轮次权重通过哈希检查、4 份续训状态与历史一致。verify 使用已保存的预测重算指标，不再次调用测试集生成。
- report 会生成 reports/local01_实验结果汇总.md。若主实验和 T5 小样均与归档完全一致，再将 Word 及 Markdown 初稿复制到 reports，保留已修改的版本。其他运行只汇总各自数据，避免沿用旧结论。也可直接打开 code/drafts/course-report-local01.docx。
- 填写姓名、学号和班级，结合自己的实验过程修订 AI 心得，检查 Word 分页，按“学号-姓名-班级”另存。提交源代码时保留分支版本和本说明，排除个人数据、权重与日志。

## 二、从零运行

在一个新目录中执行以下命令。需 Git、Python 3.11 和本课程的四库数据。原机已有环境无需重装。新机器建议把仓库和运行产物放在不同目录，路径含空格时保留引号。

~~~powershell
git clone --config core.autocrlf=false --branch exp/06-local-workflow https://github.com/Rose2476830928/MLqimo.git code
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r code\requirements-local.txt
& $py -c "import sys,torch; print(sys.version, torch.__version__,torch.cuda.is_available())"
~~~

有冻结包时设置实际 ZIP 路径。默认位置为工作目录上一级的 MLqimo_AutoDL\poetry_full.zip。新一轮完整复现请给出新的运行编号。

~~~powershell
$data = (Resolve-Path '..\MLqimo_AutoDL\poetry_full.zip').Path
& $py code\run_local.py all --series repro01 --data $data --with-t5
~~~

只有原始文件时，将下一行路径改成含 data\raw\CCPotery 和 data\raw\couplet 的项目根目录。两套命令选用一套即可。

~~~powershell
& $py code\run_local.py all --series repro01 --raw-root 'D:\课程项目' --with-t5
~~~

原始文件保持只读。prepare_original.py 提取和分组，rebuild_data.py 重建，freeze_dataset.py 去掉训练集 22 条重合后半篇。运行目录下的 rebuild-随机串 保存新的数据、清单、审计与 build.log。记下 Verified data 打印的 ZIP 路径，续训改用 --data 指向它。校验目标为 29,660,170 字节，SHA-256 为 bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c。若不匹配，检查原文件、预处理脚本换行及 Python 环境。不要手改哈希。

## 三、分步执行与故障处理

以下命令与完整流程对应，不必在 all 完成后再逐项执行。延用上面的 $py 与 $data。只做 GRU 时可省去 fetch、probe，或从 all 去掉 --with-t5。选型期间运行到 train 即可。

~~~powershell
$common = @('--data', $data, '--series', 'repro01', '--device', 'cpu')
& $py code\run_local.py bootstrap @common
& $py code\run_local.py prepare @common
& $py code\run_local.py fetch @common
& $py code\run_local.py probe @common
& $py code\run_local.py check @common
& $py code\run_local.py train @common
# 确认方案已锁定，只有固定复现或最终评估才执行以下步骤
& $py code\run_local.py test @common
& $py code\run_local.py verify @common
& $py code\run_local.py report @common
~~~

| 步骤 | 验收与排障 |
|---|---|
| bootstrap | accepted 是独立的本地 stable 工作副本，提交固定为 7458fe18f19ed7bfdc93de08a90c291a76f432a8。它不会更新远程 stable。若有改动，保留目录，用 --home 指定新位置。 |
| fetch | 从 [孟子 T5](https://huggingface.co/Langboat/mengzi-t5-base/tree/6616a21ba6f42867e2c14ef4c84ef44e22af3248) 拉取固定版 config.json、spiece.model 和 model.safetensors。查看 models/mengzi/files.json。下载中断可再次 fetch。 |
| probe | 离线校验三份文件，冻结其余参数，只更新最后一个解码块。32 条训练、8 条验证、4 步。输出 decoder_last.pt 与 summary.json。小样失败可先独立完成 GRU。 |
| check | 验证损失实现、8 条记忆、断点恢复及两任务 256/32 小样。读取 preflight/checks.json。不要用小样 BLEU 评判正式质量。 |
| train | 只用训练与验证分区。p3、p1、plain 对应诗词注意力 0.003、0.001 和无注意力 0.003，c3 对应对联注意力 0.003。每轮第 1 批、每 50 批及轮末写状态。日志出现 RESUME 表示从 last.pt 恢复。三轮结束写 lock.json。 |
| test | 加载锁定的最佳权重，分别输出 poetry_test.json 和 couplet_test.json，再写 summary.json。完整结果存在时跳过重复生成。后续探索只使用验证集。 |
| verify / report | 复核配置、权重、B0 和保存预测，导出汇总。若缺文件，先恢复对应编号的原始目录，不可混用两个实验的状态。 |

训练中断后原样重跑 all，保留 --series、--home、--data、设备和 Python 环境。训练器会跳过已完成的配置并读取断点。若仅导出文档，无需启动模型。local01 的小样编号是 t5probe01，后续为 t5_加运行编号。CPU 训练使用 6 个算子内线程，孟子试跑使用 3 个。不要给 Python 添加 -O，校验使用了断言。

## 四、结果解释与迁移

| 测试任务 | 样本量 | 统计基线 | GRU 自由 | GRU 等长防重 |
|---|---:|---:|---:|---:|
| 诗词 BLEU-4 | 824 | 0.39330 | 0 | 0 |
| 对联 BLEU-2 | 4,000 | 2.99762 | 1.59490 | 1.87745 |

诗词全量训练 6,806 首。对联从 719,195 条中抽 30,000 条，两种方法使用相同子集。主指标均未超过基线。BLEU 使用单参考字符级语料评分、无平滑、0 至 100 标度。四组训练批次合计约 248 秒，不含生成、验证、文件读写与模型拉取。单种子结果不可外推到完整对联训练。孟子小样有 6 条空输出，只证明可以更新参数。

迁移到 T4 或租用机器时，安装适合该机器的 CUDA 版 PyTorch，并核验 torch.cuda.is_available()。保持同一数据摘要，另开 --series gpu01，先运行 check --device cuda，确认成功再运行 train --device cuda。使用 --home 指向能持久保存的目录。默认核心流程仍为 GRU，完整 T5 路线见 [Colab 手册](workflow.md)。本阶段未启动付费 GPU，未在 CUDA 实测。

新方法从实验分支另开分支，先改验证方案，记录提交与训练快照，再更新入口的 PIN。当前入口刻意固定历史训练提交，直接编辑开发目录的 workflow.py 不会改变确证实验。Git 只保存代码、报告与轻量指标。不要上传原始数据、权重、访问令牌、完整日志和逐条预测。
