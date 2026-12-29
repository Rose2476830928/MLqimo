# 阶段05：诗词中等规模诊断（运行前冻结）
基点 399243f445c08bebf462edc65fabd95f08095a56；分支 exp/05-gru-scale。
目的：增加训练样本并解除128 token截断，检查真实生成是否改善。两项同时改变，不能将差异单独归因于数据量或长度。
- 训练/验证：冻结ZIP SHA256 bc0e57b781050dd2d59f6d57bd2eeeb58e93b095581cf530c6e4d0283b8be53c；用既有 sample(seed=42) 分别抽1024/128条；不进行测试评分。B0以同一实际训练和验证子集重新拟合及评价。
- GRU+Attention；FP32、dim256、batch16、Adam lr0.001、clip1、dropout0.2、10线程、5 epoch（320更新步）、seed42、limit257、greedy、最低验证loss选轮次。同阶段04的架构和主要超参，调整样本与上限。
- 工程门禁：数据哈希/泄漏、零训练及验证截断、有限loss、320步完成、检查点可读、128条生成。质量诊断：非空率≥95%，BLEU-4与同子集B0比较、等长率、长度比中位数（参考区间0.5–1.5）、输出去重及重复二元组占比；低于B0/长度严重偏差视为待诊断，不声称效果通过；这些是工程诊断标准，非学术公认阈值。
- 不新增模型、不动stable/main、不上传权重/原文本。保存数字汇总；未完成不得写成实验结果。
- 运行：python -u gru_train.py train --mode diagnostic --task poetry --model gru-attn --data <ZIP> --out <RUNS> --run scale01 --device cpu --epochs 5 --batch 16 --dim 256 --threads 10 --limit 257 --lr 0.001
