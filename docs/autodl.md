# AutoDL 正式训练操作手册（2026-12-29）
## 0. 已冻结的材料
- 训练代码：stable @ 3abee30dd6bcbc1b19b6fbb61b670e6b083cfe7a；不要修改、pull 或 checkout 其他分支。
- 正式上传文件：poetry_full.zip（29,660,170 字节），SHA-256 bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c。四个来源均在同一 ZIP 内，不解压。
- 本地重建基于原始文件；诗词先按完整正文去重、近似版本和相同输入分组、seed=42 组级 80/10/10，再剔除训练目标与验证/测试标准化后目标重复的 22 条（完全相同 17、仅标点/空白差异 5）。不是历史数据逐字节复现。
- 数据、环境、权重、完整日志、私有预测均在 /root/autodl-tmp，不推 GitHub。操作分支只提供工具，正式 stable 始终不变。

## 1. 训练分支保护与租赁
管理员在 GitHub 仓库 Settings → Branches → Add classic branch protection rule，匹配 stable，要求 PR，禁止 force push/删除及管理员绕过；没有已注册 CI 检查时不要假设 status checks 已生效。当前连接无法替管理员配置保护，需手工完成。训练脚本自身检查 SHA。分支保护完成后再租用。
选择单卡 RTX 3090 24GB 为优先方案；若 4090 24GB 的小时价差较小且可用，可以比较其实际耗时；T4 16GB 仅为低小时价备选，不能凭单价判断总成本。实际价格和库存以控制台为准。本次不需要 A100、多卡。选择官方 PyTorch 镜像：Python 3.11，CUDA 12.x，建议 PyTorch 2.6+；选择兼容镜像比手装 CUDA 简单。数据盘至少 50GB。完成前不要释放实例。
打开 https://www.autodl.com/ → 容器实例 → 租用；创建后关机 → 无卡模式开机。无卡 0.5 核/2GB，¥0.1/h，重新正常开机时可能需等待显卡空闲。官方：https://autodl.com/docs/save_money/ 。不要在无卡完整加载 T5；下载、审计、依赖配置可以无卡。

## 2. 最简单上传：JupyterLab
实例控制台 → JupyterLab → Launcher → Terminal。先粘贴：
```bash
mkdir -p /root/autodl-tmp/MLqimo/data
cd /root/autodl-tmp/MLqimo
git clone -b stable https://github.com/Rose2476830928/MLqimo.git code
git -C code rev-parse HEAD
git -C code fetch origin exp/05-data-autodl
git -C code show origin/exp/05-data-autodl:scripts/autodl.sh > autodl.sh
bash -n autodl.sh
```
在 JupyterLab 左侧文件栏双击 autodl-tmp → MLqimo → data，点上传图标，只上传本次正式 poetry_full.zip。不要上传旧包、原始数据目录或解压。如果 JupyterLab 不可用，SCP 在 Windows PowerShell 执行（替换端口和主机）：scp -P <端口> "D:\workspace\MLqimo_AutoDL\poetry_full.zip" root@<主机>:/root/autodl-tmp/MLqimo/data/
官方文档：https://www.autodl.com/docs/jupyterlab/ 和 https://www.autodl.com/docs/scp/ 。

## 3. 无卡准备：一条命令
```bash
cd /root/autodl-tmp/MLqimo
bash autodl.sh prepare
```
自动进行：校验 ZIP 和 stable SHA → venv（复用镜像 CUDA torch） → 安装锁定依赖 → 诗词完整审计/B0 → 下载并冻结 Hugging Face revision → 检查离线缓存。需看到 PREPARE OK。审计首行 6806 0 (6806, 837, 824)，B0 n=837 / BLEU-4=0.32308，标准化片段无跨集重复。如 GitHub/HF 网络慢，执行 source /etc/network_turbo 后重试。https://autodl.com/docs/network_turbo/ 。若无卡内存不足：停止，先确认上传和下载完成，再在 GPU 模式完成剩余准备；不要忽略失败。代码与数据路径均放数据盘。

## 4. GPU 开机：先小样
控制台关机 → 正常开机 → JupyterLab Terminal。
```bash
cd /root/autodl-tmp/MLqimo
bash autodl.sh smoke
```
自动检查显卡、完整 13 项测试（不允许跳过），Smoke 首步主动暂停，检查 progress，恢复至第 4 步，核验 8 条验证与非空输出。查看显示的 5 条样例，方向是否正确，是否重复异常。成功出现 SMOKE OK。失败不启动 Full。首次保存前失败保留故障目录，在同一命令前设 SERIES=02；所有后续命令均沿用该 SERIES。

## 5. Full：后台训练且保留日志
```bash
cd /root/autodl-tmp/MLqimo
nohup bash autodl.sh train > logs/full_01.log 2>&1 &
echo $! > logs/full_01.pid
tail -f logs/full_01.log
```
Ctrl+C 仅退出 tail，不停止后台训练；关机则会停止训练。脚本以锁避免并发写同一输出。参数固定：3 epoch、有效 batch 32、micro 2、lr 5e-5、FP32、639 个更新步、seed 42、截断 256 tokens、AdamW、贪心解码。验证损失最低轮次为最佳，不使用测试集调参。若卡长时 OOM，先保留日志、停止；不能边跑边改参数。估价依据前 20–30 步平均秒数，639×秒/3600 加三轮验证、保存和最终生成。预先记录控制台小时价；以总费用而非小时价作选择。
检查：tail -n 30 logs/full_01.log；cat runs_v3/t5_poetry_full_01/progress.json；nvidia-smi。

## 6. 中断恢复
若进程确实停止且有 progress.json，开同一实例同一 GPU 型号，运行：
```bash
cd /root/autodl-tmp/MLqimo
nohup bash autodl.sh resume >> logs/full_01.log 2>&1 &
```
只允许同一代码、数据、revision、环境、RUN。检查点约每 600 秒及 epoch 边界保存，部分未保存步数可能重跑。首次保存前失败保留故障目录，重新用 SERIES=02 执行 smoke 和 train；不要覆盖旧目录。不要同时开两个训练进程。

## 7. 保存结果、关 GPU
确认 history.json 的三个步数 213/426/639，validation.json 的 n=837，且结束无异常。随后立即关 GPU；用无卡模式开机运行：
```bash
cd /root/autodl-tmp/MLqimo
bash autodl.sh report
```
如果未画图，激活 /root/autodl-tmp/venv/t5/bin/activate，pip install matplotlib 后重跑 report；聚合 metrics.json 已先安全导出或可重跑。保存 runs_v3/t5_poetry_full_01/{config.json,history.json,validation.json,b0_validation.json,truncation.json,loss.jsonl,loss.png,validation_private.json,epoch*.pt,last*.pt,last*.json,progress.json} 及 logs。检查点可能较大，建议用 JupyterLab 下载小文件，用 SCP 下载模型权重（本地执行）。下载验证完成再考虑释放实例。metrics.json 位于 runs_v3/summaries/t5_poetry_full_01-validation/metrics.json，单独下载并发回；不要提交私有预测、文本语料、权重、完整日志或密钥。后续在独立 results/ 分支提交审核后聚合结果；不直接 push stable 或 main，不自动发起测试。
本阶段仅完成诗词 T5 基线；couplet 在 stable 上只支持 Smoke，需按作业实验大纲实现第二阶段正式训练。GPU 未租赁、未实际训练，Linux 脚本首次运行需 bash -n 与测试通过。Windows 本地复制训练代码的 12 项测试通过、1 项 tiny T5 因缺少深度学习依赖跳过（不是 13 项全过）。
