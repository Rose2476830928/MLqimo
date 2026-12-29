# 阶段 04：本地 CPU 训练与云端迁移指南
适用：exp/04-cpu-gru（基点 stable@3abee30）。本阶段只验收小样；不要修改 stable/main，也不要绕过正式训练门禁。

## 1. 作业与实验对应
|作业章节|对应执行|证据|
|---|---|---|
|模型描述30分|B0、GRU+Attention、无注意力GRU|初稿公式和代码|
|模型实现27分|固定数据、核心模型、学习率比较、对联|配置、验证和锁定后测试结果|
|分析12分|损失曲线、注意力消融、典型错误|history.json、validation.json、私有预测|
|前沿5分|docs/frontier.md 与原文复核|参考文献|
|AI体验5分|实际调试及人工复核记录|Issue|
|参考3分/代码15分|引用与固定提交|本指南与仓库|

## 2. Windows：先开独立干净工作区
现有本机数据 ZIP 已核验，位于 D:\workspace\MLqimo_AutoDL\poetry_full.zip，SHA256 为 bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c。
不要覆盖已有 qimo 文件夹。PowerShell：
```powershell
Set-Location D:\workspace
git -c core.autocrlf=false clone -b exp/04-cpu-gru https://github.com/Rose2476830928/MLqimo.git MLqimo_CPU_repo
Set-Location MLqimo_CPU_repo
git rev-parse HEAD
git status --short --branch
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
$DATA = 'D:\workspace\MLqimo_AutoDL\poetry_full.zip'
$OUT = 'D:\workspace\MLqimo_CPU_runs'
Get-FileHash $DATA -Algorithm SHA256
```
需 GitHub 现有授权；不把令牌写入命令、脚本或日志。复用已安装 torch 2.12.0+cpu，无需重新装全局依赖。psutil 可选，若不可用内存采样为空。若需安装依赖，在项目虚拟环境内完成。

## 3. 复现小样与恢复
```powershell
python -u gru_train.py train --data $DATA --out $OUT --run smoke01 --device cpu --pause
python -u gru_train.py resume --data $DATA --out $OUT --run smoke01 --device cpu
Get-Content "$OUT\smoke01\progress.json"
Get-Content "$OUT\smoke01\validation.json"
```
种子42，256训练/32验证，字符词表仅由小样训练拟合，1轮16步，batch16，dim256，dropout0.2，lr0.001，输入与目标最大128 token。预期首步暂停 offset16，恢复后完成 step16。首次实验发现过早EOS导致全部空输出；这不算生成门禁通过。
另起 RUN 进行五轮诊断（不覆盖首轮）：
```powershell
python -u gru_train.py train --data $DATA --out $OUT --run smoke02 --device cpu --epochs 5
```
若中断，用相同参数与 RUN 将 train 改为 resume。生成非空、损失有限、人工检查重复与截断之后才决定是否进入下一阶段。小样 BLEU 不与完整验证 B0 比较。

## 4. 正式训练（待验收与批准 stable 集成）
完整模式强制要求 clean stable，当前 stable 仍是 T5 基点，不可直接执行下方命令。先在 exp 分支验证训练、恢复、生成、对联和 GPU 接口；验收后经用户确认快进/合并 stable，不强推、不改 main。以下为候选配置，并非已冻结结果。完整训练/验证的128 token截断数已核验（train 输入227/目标220、val 输入29/目标29），建议下一阶段以257 token覆盖两集合已测最大字符长度，真实测速后才冻结15轮或更合适预算。每个新配置另起 RUN。
```powershell
# 仅限阶段验收后，且 stable 已包含 gru_train.py
python -u gru_train.py train --mode full --task poetry --model gru-attn --data $DATA --out $OUT --run p_gru_attn01 --device cpu --epochs 15 --batch 16 --dim 256 --threads 10 --limit 257 --lr 0.001
# 同口径注意力对照
python -u gru_train.py train --mode full --task poetry --model gru --data $DATA --out $OUT --run p_gru_plain01 --device cpu --epochs 15 --batch 16 --dim 256 --threads 10 --limit 257 --lr 0.001
# 独立学习率对照
python -u gru_train.py train --mode full --task poetry --model gru-attn --data $DATA --out $OUT --run p_gru_lr01 --device cpu --epochs 15 --batch 16 --dim 256 --threads 10 --limit 257 --lr 0.0005
```
采用最低验证损失最早轮次；当前实现固定轮数，尚未实现 early stopping。比较完整验证 n=837 的统一 BLEU-4、等长、空输出和各来源结果。先定模型、配置与解码，再将相同命令 action 改为 test；不反向调参。
对联：先使用 --task couplet --mode smoke，验证基本流程、吞吐与内存。正式预算根据实测确定；使用 --train-size 30000 可固定种子抽样，但不得称全量；完整 val=37742、test=4000；评分 BLEU-2。对联完整流程尚未本轮实测。

## 5. 云端扩展（无需重写模型）
- GRU CLI 支持 --device cuda / auto；当前为 FP32。CPU 与 GPU 各起新 RUN，不直接跨设备续训（配置校验拒绝），AMP/梯度累积尚未实现。
- Colab T4：由用户选择托管 GPU、挂载 Drive、克隆指定分支并锁定提交。DATA 指向同一 ZIP，OUT 指向 Drive 下独立目录，先执行 python -c "import torch; print(torch.cuda.is_available())"。命令沿用上文，设备改 cuda、另起 RUN。切勿两个会话写同一 RUN。若 Drive 断线，先确认 last.pt 完整可读，不保证云存储原子写。
- RTX4090：同一仓库与冻结包。使用 Linux 环境自带兼容的 CUDA PyTorch，保持 CPU/GPU 的模型与数据协议一致；不向 CPU 环境全局安装 CUDA。
- T5：既有 baseline.py 和 docs/workflow.md 独立保留，仍按原基点和 T5 门禁操作；GPU 有条件时完成全验证，然后比较。不同模型的词表不同，loss 不直接比较。
- GitHub 只同步代码、文档、轻量汇总；原始数据、权重、私有预测、完整日志留本机或 Drive。

## 6. 产物和提交
每个 RUN 保留 config.json、vocab.json、truncation.json、progress.json、last.pt、epochN.pt、history.json、validation.json、b0_validation.json、validation_private.json。检查点包含模型/Adam/RNG与步进位置；每约60秒、首步、每轮结束保存。当前只保留一个 last.pt 槽，尚未验收 Drive 断线恢复；如损坏保留证据另起 RUN。不要公开 *_private.json。
阶段分支：exp/04-cpu-gru；建议后续 exp/05-gru-tuning、exp/06-couplet、exp/07-gpu-compare。记录 Issue、基点、提交、参数、真实结果和遗留风险；通过后再关闭。最终主分支合并须用户确认。

## 7. 本轮结果（2026-12-29）
|实验|训练/验证|更新步|训练Loss|验证Loss|BLEU-4|等长率|空输出|
|---|---|---:|---:|---:|---:|---:|---:|
|smoke01|256/32|16|7.292205|6.579597|0|0|32|
|smoke02|256/32|80|5.581980|6.305270|0|0|0|
两次运行使用同一真实训练/验证小样。首轮主动暂停后另进程恢复至16步；五轮诊断在不改变小样与其他设置的情况下重新训练。五轮输出有22种不同字符串，仍存在严重长度偏差，不能视为模型效果验收。仅训练步累计94.358秒，13.565样本/秒；采样RSS最大480374784字节（约0.447 GiB，并非系统峰值），参数量2827354（小样词表）。完整诗词 B0 本轮复算 BLEU-4=0.32308，等长率0.6762246117，空输出0，n=837，分来源0.33458/0.57416/0（分别情感、句意、词语）。小样与完整B0不直接比较。
128 token 的截断审计：完整 train 输入227、目标220条；val 输入29、目标29条。train/val 最大原始字符长度分别为249/255、246/246（输入/目标），下一阶段建议预先冻结257 token，以覆盖已核实的训练/验证最大输入与目标长度；此参数尚未实测，不能声称解决生成质量。
初次本地运行使用从基点复制的 corpus.py 与新增 gru_train.py，PowerShell 写入时两文件末尾比远端多一个空行，程序内容一致但文件字节哈希不同，因此本地 smoke01/02 不能直接用远端克隆恢复；克隆后请创建新 RUN。下一阶段优先扩大真实训练样本并校验生成方向、长度与收敛，不把质量差异归因于 CPU 数值精度。本轮未执行测试评分、对联实际训练和CUDA训练。

额外核验：首轮暂停/恢复后的完整权重与未暂停的五轮运行第1轮权重逐张量完全相等；两种注意力开关的前向形状(2,3,12)且数值有限。