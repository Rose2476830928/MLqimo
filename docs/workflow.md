# MLqimo 操作手册

## 先跑通一次

1. 打开 [云端 Notebook](https://colab.research.google.com/github/Rose2476830928/MLqimo/blob/exp/01-colab-baseline/notebooks/colab_baseline.ipynb)，如 Colab 无法解析包含斜杠的分支，从 [GitHub 文件页](../notebooks/colab_baseline.ipynb) 下载后在 Colab 上传。使用托管 GPU 运行时，优先 T4。在 Colab Secrets 中允许此可信笔记本访问已有 GITHUB_TOKEN。
2. 依次执行 1–5。第 1 格确认 DATA 指向 Drive 中已整理好的 ZIP 或根目录。若文件在子目录，只调整 DATA。不要在 Git 目录下解压。第 2 格显示分支、代码 SHA。第 3 格安装依赖并检查 GPU 和单测。第 4 格核对划分和频数对照。第 5 格跑 1 步并主动暂停。
3. 检查 Drive 中已有 config.json、progress.json、last1.pt 及同名校验文件。第 6 格在独立进程恢复。更严格的检查是在第 5 格后断开并删除运行时，重新分配相同环境，重跑 1–6。已有 RUN 会读回原 SHA 并跳过第 5 格。不要让两个运行时同时写入一个 RUN。
4. 第 7 格查看结果。第 8 格仅用于 stable 最终测试，第 9 格预览公开摘要，第 10 格提交。三者默认关闭。初次验收执行至第 7 格即可。对联用另一个 RUN，改 TASK 为 couplet，重新执行 1–7。正式对联配置待吞吐实测。

**解释运行位置**　托管模式在 Colab 云端 GPU 执行，断线后最重要的是 Drive 内已保存且校验通过的状态。Colab 本地运行时在自己的 Jupyter 或 Docker 中执行，使用本机 CPU，不能借用托管 GPU。只连接可信本地服务，只执行审核过的代码，服务 URL 中的 token 不可分享。本地直接使用 CLI，替换数据路径并跳过 drive.mount。参见 [Google 的运行时说明](https://research.google.com/colaboratory/local-runtimes.html)。

## 目录与分支

| 位置 | 内容 |
|---|---|
| 本地 MLqimo | Git 工作树。baseline.py 为命令入口，corpus.py 读数据与评分，state.py 管保存，publish.py 导出 |
| Colab /content/ml-*/MLqimo | 每次新会话从指定分支新克隆。代码固定到实际 commit，非持久化 |
| Drive /MyDrive/MLqimo/poetry_full.zip | 数据包中应唯一包含 poetry 或 couplet 下 train.jsonl、val.jsonl、test.jsonl。允许外层目录。忽略包内旧脚本 |
| Drive /MyDrive/MLqimo/runs_v2/<RUN>/ | 配置、截断数、检查点、各轮权重、私有预测与汇总。不要把此目录初始化为仓库 |
| Git results/<RUN>-validation/metrics.json | 汇总指标、超参数、提交、模型修订和数据哈希。测试另用 -test 目录 |

原始诗词指令文件不能直接传入。每行须有非空字符串 x、y。诗词还应有来源列表 sources。若无来源，程序打印空计数，须补齐来源再做分库分析。源文件若用其他键名，先核对语义，在独立分支改读取器，不自动把情感标签当成续写目标。

**分支策略**　当前 exp/01-colab-baseline 只做小样。后续从已确认的基点开 exp/02-... 等同级分支，按需合入 develop。验收通过后再建立或推进 stable，生产训练只认 stable。最终以获确认的提交发起到 main 的定稿合并。每次改代码新建阶段分支，不用更换 RUN 代替版本管理。

### 本地开发（在新目录执行一次）

```bash
git clone -b exp/01-colab-baseline https://github.com/Rose2476830928/MLqimo.git
cd MLqimo
git rev-parse HEAD
python -m unittest discover -s tests -v
python baseline.py audit --data ../poetry_full.zip --out ../runs_v2 --run audit01
```

以上使用 Python 3.11+ 和 Git，无需本地 PyTorch。数据路径按实际位置调整。下一阶段示例，编辑对应文件之后执行提交部分。

```bash
git switch -c exp/02-data-review
# 编辑并检查后
python -m unittest discover -s tests -v
git add -- corpus.py tests/test_workflow.py
git diff --cached --stat
git diff --cached --check
git commit -m "Review split checks and tests"
git push -u origin HEAD
```

### Colab 命令速查

第 1–3 格负责挂载、认证、克隆、安装和检查。第 2 格用临时 GIT_ASKPASS 读取仅传给 Git 子进程的 Secret，实际调用 git clone -b 指定分支。远端 URL 不含凭证。每次新会话均需从第 1 格开始。在已执行第 4 格的环境中，下列命令分别对应一次小样的三个步骤，无需与第 5–6 格重复运行。

```python
experiment("audit")
experiment("train", "--pause")  # 只限全新 smoke RUN
experiment("resume")             # 应看到 resumed 0 8 1，随后到 step 4
```

正式训练仅在 stable 通过小样后，将第 1 格设为 BRANCH="stable"、MODE="full"、TASK="poetry"，更换 RUN，例如 t5_p_v2_01。第 5 格将连续训练，第 6 格只恢复未完成训练。重新复现实验使用新 RUN，将原 config.json 中 commit、revision 分别填入 PIN、REVISION，使用同一数据哈希和运行环境。新会话的驱动、硬件及内核存在差异，不能保证浮点逐位一致。依赖版本不匹配时优先恢复原环境。

## 前后检查清单

**启动前**

- [ ] 确认是云端 GPU、正确分支、干净提交和独立 RUN，保留旧 t5_p01。旧检查点未验证兼容，不直接转入本流程。
- [ ] 检查 Drive 容量。FP32 AdamW 同时保留两个完整状态、写入中的临时状态和逐轮权重，建议预留约 15 GB 或按实测大小另加余量。空间不足先处理容量。
- [ ] 检查数据哈希、来源覆盖、输入输出方向和截断。诗词允许 6,828 经后半诗完全一致过滤至 6,806，或输入已为 6,806，验证 837，测试 824。对联预期 719,195 / 37,742 / 4,000。程序检查整诗精确跨集重复和对联跨集同上联。近似重复另需原始清洗证据。
- [ ] 不用测试集选参数。读取测试文本仅为既有划分和泄漏核查，测试评价单独受控。

**完成后**

- [ ] 小样从 step 1 的 offset 8 恢复至 step 4，累计处理 32 条。history.json 有 1 轮且损失有限，validation.json 中 n=8，检查 empty 和 validation_private.json 文本。小样用于流程验收，不证明泛化。
- [ ] 正式模型以验证损失最低轮次为准，平局选最早。history.json 记录按有效 token 加权的训练及验证损失。仅在比较方案冻结后运行第 8 格。
- [ ] 每个优化器步结束检查是否距上次保存达到 600 秒，另在轮末验证前后保存。写入时轮替两个槽位，记录 SHA-256。中断后选择校验通过的最新槽，均失效则停止。检查点包含模型、AdamW、随机状态、轮次、偏移、损失累计和历史。按种子和轮次重建顺序，学习率恒定，无调度器或混合精度缩放器。只加载自己可信 Drive 的文件。
- [ ] 如果首次保存前中断，保留故障目录，换新 RUN。若观察到 OOM，记录阶段与批量后另起分支调整，不在原 RUN 改配置。
- [ ] 只允许经审核的轻量汇总进入 Git。第 9 格按白名单导出，单份上限约 16 KB。运行输出、原始日志、路径、预测文本、数据和权重留在 Drive。额外曲线或日志需先脱敏审查并单独调整白名单。
- [ ] 第 10 格检查现有身份和分支。失败时检查 git var GIT_AUTHOR_IDENT 和 git var GIT_COMMITTER_IDENT 的返回状态，不设置身份，不粘贴输出到公开 Issue。无身份时将预览出的单份 metrics.json 下载到已有身份的本地同分支对应路径，核对其 commit，再只提交这个文件。分支已前移时保留原训练 SHA 并在最新同分支提交汇总，绝不强推。

## 结果追踪与故障记录

第 7 格的 config.json 保存实际代码、模型 revision、软件版本、GPU、原始划分哈希与过滤数量。progress.json 仅说明上次成功保存的位置。history.json 在训练轮次都结束后写入。validation.json 存在表示已完成生成和评价。再次运行第 6 格不会覆盖已完成结果。

每阶段 Issue 使用“问题与证据 / 原因 / 修改与提交 / 复现步骤 / 验收结果 / 未决事项”。只填写去敏内容。记录负面结果。报告、Issue 和提交号三者相互对应。
