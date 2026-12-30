# 本地 Codex 接管与 Colab 并行验证

[预先约定](11-protocol.md) · [原计划](11-plan.md) · [阶段十交接](10-handoff.md) · [T4 入口](../notebooks/colab_t4_11.ipynb)

## 给 Windows 本地 Codex 的任务

请接管 MLqimo 阶段 10C、10D 和 11A–B 小样。先读唯一项目根 D:\桌面\大三上\ML\qimo\qimo 的 AGENTS.md、docs\LAYOUT.md，核对 08、09 是否已归档，遇到个人改动只列差异。训练工作区为 D:\workspace\MLqimo_local。读 exp/11-attention 的 AGENTS.md 和本页，检查基点 87a2622、协议 836ed30、程序 47cad15。不要切换已有检出、覆盖任何断点或上传私人结果。只用本机 CPU，不启动正式训练，不动 stable、main、exp/10-colab-recovery。只读取训练和验证内容。

先检查 runs\metrics10。若两任务齐全，核对输入摘要与汇总，不重复跑。若没有结果，按阶段十交接页从 e999224 检出 code10，核对原包和八份预测，执行原 replay10.py --check 及真实重排。缺件或签名不符停止对应实验，保留现场。确认 verified、varied、changed、覆盖率及筛查结果。只有入围才提供相应任务的 100 行 blind.csv，不提供密钥。使用真实人工评分。同步汇报基准、指标变化、有效数和匿名化案例分析。阶段十一可以先做下面的代码及小样检查，不用等待人工评分。

### 本机命令

使用已有 Python 3.11+ 的 CPU PyTorch 环境。PowerShell 每条命令失败均停止并查原因。已有同名目录先核对，禁止覆盖。Git 使用 LF。

```powershell
Set-Location -LiteralPath 'D:\workspace\MLqimo_local'
if (-not (Test-Path code11b)) {
  git -c core.autocrlf=false clone --single-branch -b exp/11-attention https://github.com/Rose2476830928/MLqimo.git code11b
  if ($LASTEXITCODE -ne 0) { throw 'clone failed' }
}
git -C code11b status -sb
git -C code11b log -3 --oneline
Push-Location code11b
try {
  python -B -m unittest test10 test_review11 test_attention11 test_bridge11
  if ($LASTEXITCODE -ne 0) { throw 'tests failed' }
} finally { Pop-Location }
python -B code11b\prepare10.py --dir models\metrics10
if ($LASTEXITCODE -ne 0) { throw 'pinyin check failed' }
python -B code11b\review11.py --work . --out runs\review11.json
if ($LASTEXITCODE -ne 0) { throw 'review failed' }
foreach ($t in 'poetry','couplet') {
  python -B code11b\train11.py smoke --task $t --out "runs\gate11_$t"
  if ($LASTEXITCODE -ne 0) { throw "smoke failed $t" }
}
```

原有 review11.json 若已验证匹配可复用。小样从训练池固定抽取 8 条满足等长、长度不超过 64、诗词无重复二元组的材料，确保目标在受约束解码下可生成。这项筛选只用于记忆检查。200 次更新后至少精确复现 6 条，第二步断点最大参数差小于 1e-5。报告 gate.json、Python 和 torch 版本、耗时、空闲磁盘及失败日志摘要。小样不计入课程成绩。

### 正式实验留待独立验收

仅在代码获准进入 stable、重新通过同提交小样且用户明确同意正式训练后，在该干净检出使用 train11.py train --task poetry --arm T0 --gate 对应小样目录 --out 新目录。T0 到 T3 子目录共用一个任务父目录。中断后相同参数改用 resume，仅从完整轮次恢复。若首轮未完成或有残留半写入文件，保留目录，另起 RUN。禁止并发写同一目录。每轮记录训练耗时、生成交叉熵、两个辅助项、有效位置数和固定 32 条监测集表现。可选 psutil 记录内存，汇总画图需 matplotlib。运行 compare11.py 任务父目录 --out 新报告目录。检查 report.md、loss.png、effects.json 和各组 metrics.json。完整验证按任务分别统计。对联随后同法执行。

## Colab 任务

用户操作托管免费 T4。将已签名的原包以 MLqimo_bc0e57b7.zip 放入 MyDrive/MLqimo/，核对完整 SHA-256 bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c。使用只读 GITHUB_TOKEN。先确认 Drive 实际配额。独立编号 t4_11a，目录 runs_v11。模型训练固定 stable@3abee30，评价代码锁定 47cad15。

| 单元格 | 预期结果 | 失败时处理 |
|---|---|---|
| 1–4 | 包摘要、环境、冻结版本、T5 原版测试及评价回归通过，诗词 6806 / 837 / 824 | 检查原包、GPU、只读授权和依赖，避免混用其他版本 |
| 5–6 | 第一步暂停，恢复至 4 步并生成 8 条 | 有完整断点则同编号重连，否则保留失败目录换编号 |
| 7–8 | Smoke OK，与原评分一致，查看空行、重复、显存、磁盘 | 先核查，不凭 8 条推断实际效果 |
| 9–12 | 第 9 格默认关闭。正式训练需单独确认。开启后自动选择最佳轮并生成 837 条，另输出去敏汇总 | 检查原始输入顺序、空行和断点签名，禁止删行或修改阈值 |

仅回传 metrics.json 和 poetic11.json。没有本机基准时，云端不判定入围。本机如需逐行核对 T5 替换数，私下把 validation_private.json 与同一 RUN 的 config.json、validation.json 复制到独立目录，使用 evaluate11.py --run 目录 --phones models/metrics10/pinyin.txt --zip 原包 --baseline runs/poetry09/predict_private.json --out 新汇总文件。不得把原始文本及含输出的 Notebook 推送至 GitHub。
