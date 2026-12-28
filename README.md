# 姬路城双人局面分析

本机网页使用 Python 运行。规则、局面编辑、搜索、残局求解和模型推理共用 `castle/` 中的双人基础版规则。前端与版图资源位于 `web/`，可独立于原 Unity 工程运行。

## 启动网页

在项目根目录使用 Python 3.12 或更高版本。运行网页只需标准库。Windows 可执行以下命令。

```powershell
Set-Location C:\ai\TheWhiteCastleAi
py -m castle
```

打开 [http://127.0.0.1:5077](http://127.0.0.1:5077)。在终端按 Ctrl+C 停止。端口已占用时可用 `py -m castle --port 5078`。服务只监听 IPv4 回环地址，多个浏览器标签共享同一局面和搜索树。

1. 选择开局选牌或第 1–18 手，输入种子后生成示例。可点选版图组件，在「编辑局面」中调整卡牌、资源、骰点、家族成员和园丁结算阶段。预览不会改动搜索树，应用修改后重新建树。
2. 选择双方各自的目标，在「双方模拟策略」中选择启发式基线或训练模型。切换目标或模拟策略会重新建树，建议先保存需要保留的结果。
3. 点击「开始搜索」进行连续模拟，点击「停止」后可深入分支、关闭动作、筛选落点和指定轮末骰点。「均衡采样」会给每个开启的动作增加指定样本数。建议先用每项 2–16 次测试速度。原网页的默认大样本量在 CPU 下可能耗时很长，长时间搜索时请关注内存用量。
4. 「局面存档」保存当前节点或有效的编辑结果。「搜索存档」在至少一次终局模拟后可用，会记录路径、统计、筛选、策略、模型权重和随机数状态。重新载入后可以继续采样。

## 模型训练

使用 PyTorch 在 CPU 上自我对弈。当前机器已配置 `.env312`，可直接执行下面的训练和评估命令。在新环境中可先执行以下两行。

```powershell
py -3.12 -m venv .env312
.\.env312\Scripts\python.exe -m pip install -r requirements-train.txt
```

以下命令在独立文件中训练、继续训练、评估及启动网页。相对路径以项目根目录为准。

```powershell
.\.env312\Scripts\python.exe -m castle.train --games 24 --epochs 12 --seed 42 --eval-games 32 --output models/my-policy.json
.\.env312\Scripts\python.exe -m castle.train --resume --games 24 --epochs 4 --seed 123 --output models/my-policy.json
py -m castle.train --evaluate --eval-games 32 --seed 999 --output models/my-policy.json
py -m castle --model models/my-policy.json
```

- `--games` 指每轮训练的自我对局数。`--resume` 从导出的模型权重开始新一轮优化。默认输出 `models/duel.json`，会替换同名文件。网页在建立模型搜索树时加载权重。更新文件后可先切换到启发式，再切回模型。
- `--eval-games` 指评估种子数。每个种子交换座位各打一次，对手固定为启发式基线。`wins` 和 `meanMargin` 分别表示模型胜局数和模型一方平均终局分差。评估使用单独的种子区间。
- `castle/weak-2p.json` 来自原项目。Python 基线沿用分轮权重，对合法动作的得分、资源变化、行动链、园丁收益、灯笼和时间流逝轨等评分。模型在基线评分上学习线性修正，权重全零时等同基线。训练用合法动作掩码、终局胜负与分差奖励、策略梯度和 AdamW。导出文件是带特征名和版本的 JSON，推理无需安装 PyTorch。
- 随附模型用种子 42 训练了 12 轮，每轮 24 局。32 对换座评估中模型 32 胜 32 负，平均分差 +1.59375。它用于复现训练和推理流程，尚无证据说明胜率超过基线。

## 搜索和数据兼容

- 搜索以根节点行动方为己方。模拟时从公开剩余牌池抽牌，独立生成下一轮骰点。手动指定骰点不增加自然抽样次数。动作比较共享随机场景并按整批计数，停止时丢弃未完成的批次。
- 双方以胜率为目标时，可启用分层采样、应手复查和整手动作复用。第 17–18 手分批求解，补牌按剩余牌等概率计算，精确结果不会虚增模拟次数。胜率和分差区间用于分析，有限样本下的推荐可能改变。
- Python 版重写了启发式评分、搜索调度与估值回传。相同种子的开局和示例局面可对照原工具。启发式选枝、模拟结果和速度可能与 C# 弱档不同。
- 默认数据目录是 `UserSettings/`，可用 `--data-dir` 指定独立目录。旧项目的 `AnalysisConfigurations/*.json` 和 `AnalysisSearches/<编号>/info.json`、`tree.json.gz` 可以按原目录结构复制进来。已验证原项目的 v1 局面和 v14 搜索样本。旧树按需展开，从访问次数及直接样本重建估计，历史推荐可能变化。Python 新搜索存档使用独立版本，供本工具继续载入。用户数据不纳入 Git。
- 「BGA 导入」支持基础版双人开局、放骰前、回合确认和可还原的轮末行动。首次使用需在新服务中登录。Windows 上选择记住密码时，凭据通过当前用户的 DPAPI 加密存到 `%LOCALAPPDATA%\TheWhiteCastleAi\login.bin`。其他平台仅保留当前进程内的登录信息。服务优先使用系统代理，匿名登录页连接失败时可尝试直连。在启动前设置 `$env:Bga__AllowDirectFallback = "false"` 可关闭直连重试。
- 网页和基础版素材取自本机原项目的 `tools/WhiteCastle.Web/wwwroot` 和 `assets/Resources/Bga`。效果表由 `WhiteCastleCatalog` 双人卡牌数据导出。没有运行时跨仓库引用。

## 验证

```powershell
py -m unittest discover -s tests -v
.\.env312\Scripts\python.exe -m unittest discover -s tests -v
```

未安装 PyTorch 时自动跳过训练测试。`tests/duels.json` 记录原工具 12 个种子的动作轨迹和对照摘要，覆盖每个种子从开局到第 18 手的网页返回值、每步合法动作和终局分项计分。其他测试覆盖阶段切换、存档恢复、搜索中断、指定骰点、残局求解、HTTP 流和离线 BGA 数据。测试不登录真实账号。
