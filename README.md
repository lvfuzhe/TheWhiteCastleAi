# 姬路城双人局面分析

本机网页使用 Python 运行。规则、局面编辑、搜索、残局求解和模型推理共用 `castle/` 中的双人基础版规则。前端与版图资源位于 `web/`，可独立于原 Unity 工程运行。

## 启动网页

在项目根目录使用 Python 3.12 或更高版本。使用默认线性模型运行网页只需标准库。Windows 可执行以下命令。

```powershell
Set-Location C:\ai\TheWhiteCastleAi
py -m castle
```

打开 [http://127.0.0.1:5077](http://127.0.0.1:5077)。在终端按 Ctrl+C 停止。端口已占用时可用 `py -m castle --port 5078`。服务只监听 IPv4 回环地址，多个浏览器标签共享同一局面和搜索树。

1. 选择开局选牌或第 1–18 手，输入种子后生成示例。可点选版图组件，在「编辑局面」中调整卡牌、资源、骰点、家族成员和园丁结算阶段。预览不会改动搜索树，应用修改后重新建树。
2. 选择双方各自的目标，在「双方模拟策略」中选择启发式基线或训练模型。切换目标或模拟策略会重新建树，建议先保存需要保留的结果。
3. 点击「开始搜索」进行连续模拟，点击「停止」后可深入分支、关闭动作、筛选落点和指定轮末骰点。「均衡采样」会给每个开启的动作增加指定样本数。建议先用每项 2–16 次测试速度。原网页的默认大样本量在 CPU 下可能耗时很长，长时间搜索时请关注内存用量。
4. 「局面存档」保存当前节点或有效的编辑结果。「搜索存档」在至少一次搜索采样后可用，会记录路径、统计、筛选、策略、模型权重和随机数状态。重新载入后可以继续采样。

## 神经网络训练与搜索

推荐通过 `castle.selfplay` 训练。使用 Python 3.12 和 CPU 版 PyTorch。在项目根目录中创建环境并激活，已有环境可跳过创建。

```sh
# macOS / Linux
python3 -m venv .env312
source .env312/bin/activate
python -m pip install -r requirements-train.txt
```

Windows PowerShell 用 `py -3.12 -m venv .env312` 和 `.\.env312\Scripts\Activate.ps1`，激活后的命令相同。

```sh
# 在空目录中训练两轮，每轮 8 局，每个非强制决策最多搜索 8 次
python -m castle.selfplay --run models/puct --workers 2 --games 8 --epochs 2 --simulations 8 --eval-games 4
# 再训练两轮
python -m castle.selfplay --run models/puct --resume --workers 2 --games 8 --epochs 2 --simulations 8 --eval-games 4
# 独立评测，使用相同开局比较有无搜索。可另加 --opponent models/puct/best.json
python -m castle.selfplay --evaluate models/puct/latest.json --simulations 0 --eval-games 32 --seed 1234
python -m castle.selfplay --evaluate models/puct/latest.json --simulations 8 --eval-games 32 --seed 1234
# 打开网页，选择「训练模型」，双方都选「以胜率为目标」
python -m castle --model models/puct/latest.json
```

### 一轮训练做什么

1. 共享当前网络权重的 CPU 进程独立自博弈。每个决策按行动方编码 945 维公开棋盘、变长待结算任务序列和每个合法动作的 92 维特征。只使用剩余牌的集合，排除牌序、未来骰子和随机种子。候选动作使用现有规则的合法动作简化。
2. 256 维、6 个残差块的网络有 1,157,124 个参数。GRU 编码任务顺序，策略头根据局面和动作对启发式先验做非线性修正，价值头预测胜率、分差和双方终局平均分。唯一动作直接执行。
3. PUCT 使用策略先验、分支平均胜率和访问次数选择动作。遇到补牌、轮末骰点按公开分布抽样，连续行动按实际行动方回传。训练时加入根节点 Dirichlet 噪声，按访问分布选招。精确解出的根节点直接使用最优动作。实战评测关闭噪声。
4. 按搜索访问分布训练策略，按终局胜负和分数训练价值。按决策数限制回放池 `--capacity`（默认 8192），每轮从中随机抽取小批量 `--batch-size`（默认 128）做 AdamW 更新。默认更新次数为新增决策数除以批大小向上取整，可用 `--updates` 指定。采样、更新和评测按顺序完成。
5. 新模型分别挑战启发式和上次晋级模型。胜率严格超过 `--promote`（默认 0.55）时替换晋级模型。第 0 代为初始网络，后续训练总是从最新一代继续。晋级只用于筛选候选，不代表统计显著。

### 输出和评测

- `latest.json` 和 `best.json` 分别是最新和晋级模型，均可供网页使用。网页和搜索存档使用数据格式的权重。神经网络推理需要训练环境，原版线性模型仍可只用标准库。
- `checkpoint.pt` 保存轮次、种子、网络、晋级模型、优化器和回放池。只对自己的本地训练目录运行 `--resume`。继续训练沿用存档的种子和优化器学习率，采样、更新和评测参数按本次命令设置。
- `metrics.jsonl` 每轮追加一行，记录损失、样本量、评测起始种子、对基线和晋级前模型的胜负、分座位胜局数、平均分差和晋级代数。
- `--eval-games` 为每个对手的换座种子数，每个种子交换座位各打一局。训练、晋级和独立评测的开局种子分别位于不同区间。每局的真实掷骰、补牌、搜索、选招使用独立随机流。神经网络双方使用相同搜索预算，启发式和旧线性对手使用各自的直接策略。独立评测时 `--simulations 0` 可关闭搜索。
- `paired95` 用每组换座的平均胜率作为一个观测，在独立开局假设下用 Hoeffding 界给出保守的 95% 区间。演示命令只验证流程，判断棋力需增加独立评测种子，并与历史模型和人类高手对战。
- 网页双方均以胜率为目标时自动使用神经网络 PUCT，样本包括网络估值，未解局面优先推荐访问次数最多的动作。网页第 17–18 手仍会分批精确求解。其他目标沿用原搜索并用模型选择模拟动作。训练和命令行评测遵守每步预算，不调用网页的额外限时求解。

## 旧版线性模型

保留 `castle.train` 用于复现实验。以下 Windows PowerShell 命令将权重写入独立文件，相对路径以项目根目录为准。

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

- 白底卷轴和红、黑、白、任意色骰子板块每次触发时，如果一个选项能以相同或更低的费用覆盖另一个选项的全部收益，网页和搜索会过滤较弱的一项。费用和收益都相同时保留第一项。2 个任意资源可以替代 2 铁、2 粮食、2 珍珠或任意两种资源各 1 个。若还有 3 个任意资源，则这些资源选项中只保留 3 个任意资源。免费家臣行动可以替代支付 1 大名印的家臣行动。灯笼和水井按不同图标处理。一次放骰能依次执行的多行行动仍分别结算。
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
