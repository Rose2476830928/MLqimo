# 新窗口接续阶段 10

## 直接粘贴给新窗口的提示词

请接管 Rose2476830928/MLqimo 的 exp/10-poetic-eval 分支和 Issue #13。先读 AGENTS.md、docs/10-plan.md、docs/10-results.md 与 docs/10-handoff.md。只继续 C、D 和作业阶段总结。本分支基于 d6dda40，独立于 exp/10-colab-recovery。不要改 stable、main、旧实验或课程数据。先判断是否真正在能访问 D 盘的 Windows 本机。若仅有云端 Linux，不要重造课程数据或宣称已完成本机验证。

A 历史汇总筛选、B 公开唐诗原配辨别与补充三候选实验已经完成。公开代理得分不能写成课程生成成绩。C 要在原训练工作区调用 replay10.py，读取原签名包与八份预测，禁止读取课程 test 样本，禁止将任何私人预测、盲评内容、语料、权重推送至 GitHub。不要重训阶段 09，也不要抢先启动全量或支付 GPU 费用。先核查已有输出，再按本页命令执行；不覆盖同名结果。缺输入时先查原归档和 SHA-256；归档仅恢复到独立暂存路径，不能覆盖原件。产出后复核 metrics.json，比较选模门槛和不同候选的实际覆盖率，撰写中文阶段总结。若入围则提交匿名评分表给用户，不能自行编造人工偏好。仅同步去敏汇总、代码和方法到该实验分支及 Issue #13，更新交接状态。作业最终材料归档到唯一项目目录。

## Windows 本机步骤

- 唯一项目根为 `D:\桌面\大三上\ML\qimo\qimo`。归档前读取根目录 AGENTS.md 和 docs/LAYOUT.md。阶段 08、09 曾因权限不足未同步，先用原有 sync09.py 无参数核查。不要覆盖个人修订。
- 训练工作区为 `D:\workspace\MLqimo_local`，仅存计算和暂存产物。保留 accepted、code 与原 runs 的版本。建议将实验分支以独立检出方式置于 code10。脚本仅依赖 Python 3.11 标准库。签名检查需要 LF。下面的克隆命令只在 code10 不存在时使用。

```powershell
Set-Location -LiteralPath 'D:\workspace\MLqimo_local'
if (-not (Test-Path -LiteralPath '.\code10')) {
    git -c core.autocrlf=false clone --single-branch --branch exp/10-poetic-eval https://github.com/Rose2476830928/MLqimo.git code10
    if ($LASTEXITCODE -ne 0) { throw 'Clone failed' }
}
git -C code10 status -sb
git -C code10 log -1 --oneline
python code10\test10.py
if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
python code10\prepare10.py --dir .\models\metrics10
if ($LASTEXITCODE -ne 0) { throw 'Check pinned pinyin.txt' }
python code10\replay10.py --phones .\models\metrics10\pinyin.txt --check
if ($LASTEXITCODE -ne 0) { throw 'Check data and predictions' }
python code10\replay10.py --phones .\models\metrics10\pinyin.txt
```

prepare10.py 默认仅取公开拼音表并核对摘要。若网络无法下载，可通过 GitHub 连接器读取 [pinyin.txt](https://github.com/mozillazg/pinyin-data/blob/5294a278fbb187bd8fe966b7e83151e0416f22b3/pinyin.txt) 原始 UTF-8，保留 LF 与结尾换行，按 docs/10-inputs.sha256 校验。此步骤无需唐诗。--check 核对包、版本和数据行数，正式运行还复算原 BLEU、长度、叠字等。缺失或不一致时应停止并查明原因。

|必需输入|路径或数量|
|---|---|
|冻结包|`D:\workspace\MLqimo_AutoDL\poetry_full.zip`，SHA-256 为 bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c|
|对联|`runs\scale09` 中 B0、CNN、CNN_prior、CNN_fullprior 的四份 *_private.json，均 37,742 行记录|
|诗词|`runs\poetry09` 中 copy、predict、phrase、both 的四份 *_private.json，均 837 条记录|
|预测后备归档|`archives\phase09_private.zip`，核对同名 .sha256 和内部 sha256.json 后再用|

默认输出目录 runs/metrics10 必须不存在，若之前已启动先查实结果。中断后可指定 --out runs/metrics10_retry01。用 --work 指向另一个含 runs 的恢复目录时，同时显式给出 --zip 和 --out。课程实际运行时间、峰值内存待本机记录。

## 如何判断完成

1. 两个任务均应出现 verified。分别检查 runs/metrics10/poetry/metrics.json 和 runs/metrics10/couplet/metrics.json。baseline 应为 predict 和 CNN_prior。确认 varied、changed、覆盖率、意象微 F1、BLEU、长度和叠字指标。若基准复现失败不要调整阈值凑数。
2. 若 blind_candidate 为 null，记录未入围原因，保留基准。若有候选，向评分人仅提供该目录的 blind.csv，切勿一起给出 blind_key_private.json。盲评表保留全部 100 行，包括原样输出。1 分明显冲突或难解，3 分基本可解但普通，5 分贴切自然。语境、通顺必填，意象与形式不适用时 A、B 两边都留空。对联形式评工整，诗词形式评节奏。评分人保留 id，按 UTF-8 CSV 保存。核对输入及候选文字和原始顺序后运行 `python code10\grade10.py runs\metrics10\poetry` 或将最后的 poetry 换成 couplet。平均差为候选减基准。分数只能来自真实人工评价。
3. 当前完成的核查为云端 Python 3.12 的两次输出一致、5 个单元测试、合成盲评和两任务合成流程。没有真实课程复排数字。课程报告中区分回顾分析、外部方法实验、课程验证与最终测试。仍需针对缺失语境、通顺度、合掌及合法叠句列出正反样例。

## 可选复现公开实验

在单独的空白检出目录运行 `python prepare10.py --all`，仅存放于该检出的 inputs/，请勿 git add inputs 或提交数据。依次用 `python probe10.py` 和 `python order10.py` 输出结果到终端，与 results/10-eval 的两个 JSON 逐项核对。不要直接重定向覆盖已归档的文件。公开实验不依赖 Windows 课程原件。
