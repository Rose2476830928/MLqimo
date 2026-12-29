# 阶段 04 · T5 诗词训练卡

只使用通用中文 [Langboat/mengzi-t5-base](https://huggingface.co/Langboat/mengzi-t5-base)。同一划分上比较同位置字符映射 B0 和微调 T5。先验收恢复，再正式训练。用户操作托管 Colab，助手根据去敏结果核对。Colab 本地运行时只用本机硬件。

## 启动

打开 [Notebook](../notebooks/colab_baseline.ipynb)，选择托管 GPU，允许此笔记本读取已配置的 GITHUB_TOKEN。凭证不写进远端地址或输出。首次创建 stable 或回传指标需要该仓库 Contents 写入权限，已存在并匹配的 stable 只需读取。不要公开带输出的笔记本。

自动递归搜索 MyDrive/MLqimo，跳过权重和运行输出。ZIP 支持根目录三份 JSONL 或内嵌 poetry 目录。候选不唯一时在第 1 格指定 DATA。ZIP 允许带外层目录。只读 poetry/train.jsonl、val.jsonl、test.jsonl，不执行压缩包中的代码。每行必须有 x、y 正文和 sources 来源列表，兼容 source 和 Sematic 拼写。只有原始问答文件时先恢复原清洗与划分，不能把释义当续写目标。

| 格 | 做什么 | 观察什么 |
|---|---|---|
| 1–3 | 挂载 Drive，克隆 exp/04-drive-discovery，安装依赖，运行 13 个测试 | 托管 GPU、提交 SHA、测试通过。保留云端自带 torch。不要写入 Git 身份 |
| 4 | 三库覆盖、去标点后空值和整诗重叠检查、完整 B0 验证 | 6,828 减 22 或 6,806 减 0，最终 6,806 / 837 / 824。B0 的 n=837。共同片段需回查，整诗重叠会报错 |
| 5 | 小样 32 条训练，第一步后主动暂停 | progress.json 的 step=1，offset=8，last1.pt 与校验元数据可读 |
| 6 | 新进程恢复到 step 4 并验证 8 条 | 首次应有 resumed 0 8 1。若要验证跨会话，先在第 5 格结束后断开运行时，再重跑 1–6 |
| 7 | 展示损失、预测、截断与未知词、校验恢复证据 | n=8，损失有限，输出不可全部为空。人工查看重复和输入方向。小样 BLEU 为零也可能是无四元组命中 |
| 8 | 确认后才将 START_FULL 设为 True。首次会创建 stable，再克隆 stable，核验小样与数据后启动全量训练 | 已有 stable 只读核对，代码不同则停。不会改 main，不继承小样训练后的参数。续训自动读完整状态 |
| 9 | 展示全量验证表、三来源结果、样例和损失曲线 | 3 轮，累计 213、426、639 步。B0 与 T5 均为 837 条。多来源分组不能相加 |
| 10 | 默认为关闭。预览第 7 或 9 格汇总后才可开启 PUSH | 仅将审核过的 results/编号-validation/metrics.json 提交至本次训练分支，无身份或分支前移会停，不强推 |

第 4 格的删除规则是训练目标与验证或测试目标完全一致时排除该训练记录。行数吻合不能证明旧脚本采用同一规则。正式运行前确认原清洗记录并私下抽查各库训练样本的前后半、标点和 HTML。没有旧记录时，标明本版筛选规则和数据哈希，不能宣称复现旧版。测试只做静态泄漏检查，本 Notebook 不执行测试评分。

## 固定配置与结果

| 设置 | 小样 | 正式 |
|---|---|---|
| 训练 / 验证 | 32 / 8 | 6,806 / 837 |
| micro / 有效 batch | 2 / 8 | 2 / 32 |
| 轮数 / 更新步数 | 1 / 4 | 3 / 639 |
| 目标 | 证明训练、恢复与生成能执行 | 最低验证损失选最佳轮次，同分取最早 |

种子 42，FP32，AdamW 恒定学习率 5e-5，权重衰减 0.01，梯度范数上限 1。每个有效批次按非填充目标 token 数加权计算交叉熵。输入和目标各限 256 tokens，贪心生成最多 256 个新 token。评分对照完整参考，去掉空白和 Unicode 标点，字符级单参考语料 BLEU-4 无平滑，另报等长率与空输出数。三库均参与训练，每首诗总分只计一次。B0 始终用完整训练与验证集，小样不可直接与其比较。

所有产物位于 Drive 的 MLqimo/runs_v3。默认小样 t5_poetry_smoke_01，正式 t5_poetry_full_01。开始前检查容量。FP32 AdamW 完整恢复点约为权重体积的三倍，按一次小样和正式训练合计约 13 份单模型权重预留并额外留余量。以实际文件和 Drive 配额为准，临时写入还需要云端本地磁盘空间。

- config.json 记录运行配置、代码提交、模型版本、软件、数据哈希和来源。truncation.json 统计截断样本和未知 token。loss.jsonl 记录分批损失，history.json 在每轮后记录训练与验证损失。
- 正式训练在第 1 步、距上次保存约 600 秒后的更新步和每轮验证前后保存。先写云端临时磁盘，轮换到 Drive 中两个槽位并校验。包含模型、优化器、随机状态、历史、轮次、步数和偏移。小样只留主动暂停的第 1 步恢复点，最终看 history.json 和 validation.json。
- epochN.pt 为各轮权重。validation.json 为最佳轮次汇总，b0_validation.json 为完整字符对照。validation_private.json 含文本，只留 Drive。生成每 32 条暂存，完成后清理本次临时缓存。第 9 格保存 loss.png。
- summaries/编号-validation/metrics.json 是可回传的数字摘要。无 Git 身份时保留此文件供本地已配置的 Git 提交。不要粘贴密钥、私人路径或整份日志。

## 断线和版本

重新打开同一份笔记本，保持 SERIES，依次运行 1–7，正式训练再运行 8–9。程序从小样配置定位提交，已完成的训练会跳过。不要只重跑第 8 格，也不要让两个会话写同一个 RUN。恢复时需一致的硬件、环境、提交和数据。两个槽均失效时停止，首先确认 Drive 已完成同步。首次保存前失败则保留目录并换编号。若改代码或参数，另开实验分支和编号。若 stable 已指向另一版，先在 GitHub 比较和验收，禁止强制覆盖。

本地 CPU 开发可从仓库外执行以下命令。没有深度学习依赖时小型 T5 集成测试会跳过，其余检查仍可执行。

```bash
git clone -b exp/04-drive-discovery https://github.com/Rose2476830928/MLqimo.git
cd MLqimo
python -m unittest discover -s tests -v
python baseline.py audit --mode full --task poetry --data ../poetry_full.zip --out ../runs_v3 --run audit03
```

阶段验收记录写入对应 Issue。提供提交号、删除数、来源计数、恢复步、训练和验证损失、生成条数与空输出数。合成测试与真实结果分开记录。
