# MLqimo

用三类 CCPotery 诗词正文做前半续后半，用 couplet 上联生成下联。

- 分工固定。用户在托管 Colab 选择 GPU、执行单元格、授权 Drive 并回传去敏结果。助手负责代码、CPU 检查、分支维护、逐格指导和结果核验，不连接或代操作 Colab，不假定能读 Drive。用户本机按 CPU 开发环境规划。Colab 本地运行时只调用本机资源，仅在可信环境使用。
- 每个阶段或独立修改从明确基点开 `exp/<阶段>-<主题>`，提交后推同名分支。可用 `develop` 集成。只从已验收的 `stable` 发起正式训练。实验全部完成、用户确认定稿后才合入 `main`。不强推。
- 新云端会话重新挂载 Drive、用已有 Secret `GITHUB_TOKEN` 安全克隆指定分支并核对提交。不得记录令牌或配置 Git 身份。数据、权重、私有生成和完整日志留 Drive，禁止将 Drive 数据目录建为仓库。Git 只回传经审查的轻量结果。
- 先冻结划分、模型修订、参数、选模和解码规则，再跑小样与断点恢复。长训练定期存完整状态到 Drive。续训沿用同一 RUN 与版本，改配置另起 RUN。验证集调参，方案锁定后才测试。
- 每个阶段维护一个 Issue，记录问题、原因、方法、提交、复现步骤、实测证据与遗留风险。区分计划、模拟检查、历史日志和用户回传实测，通过后再关闭。
- 生成代码或指导时遵循[操作手册](docs/workflow.md)，给出应执行的单元格、预期输出及失败处理。选型、数据核对和验收读[研究报告](docs/frontier.md)。进展以对应 Issue 为准。

- AutoDL 迁移和四库数据重建阶段：执行 [AutoDL 手册](docs/autodl.md)，按[评分要求与实验大纲](docs/course_outline.md)推进；数据版本[清单](docs/data_manifest.json)与[本地审计](docs/data_audit.json)。仅 stable@3abee30 训练，部署辅助脚本置于仓库外。AutoDL 无卡准备、GPU smoke/resume/full，验证完成后才进入后续试验。
