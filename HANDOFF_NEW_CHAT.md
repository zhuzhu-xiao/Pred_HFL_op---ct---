# 新对话交接文档：滑动窗口轨迹隐私下的双智能体 MEC 卸载

更新时间：2026-07-20

工作区：`C:\Users\86151\Desktop\文件\Pred_HFL_op - ct - 副本`

## 1. 新对话应先做什么

请先完整阅读本文件、`innovation_point2.md` 和 `experiments/DEVELOPMENT_LOG.md`，再检查当前文件与结果。不要直接启动正式三种子实验，也不要把开发轮数值写入论文正文。当前没有本项目训练进程运行。

## 2. 文章唯一主线

文章研究：在滑动窗口轨迹隐私约束下，用离散智能体选择隐私模板和 MEC 服务器，用连续智能体选择隐私预算和卸载比例，通过双智能体 factor-wise PPO 解决混合离散—连续联合卸载问题。

当前方法仍是双智能体：两个独立 actor 加一个共享集中式 critic，属于集中训练、分散执行（CTDE）。离散 actor 负责模板与服务器，连续 actor 负责预算与卸载比例；两个 actor 使用同一共享 critic 产生的 GAE，但参数和优化器相互独立。

## 3. 用户的硬性要求

- `innovation_point2.md` 必须视为论文，不是开发草稿本；调试记录、失败实验和解释材料放到独立文档。
- 理论建模与优化目标不是机械冻结；发现逻辑问题要先向用户说明，确认后再改稳定内容。
- 不允许擅自增加“保护层”等原文没有、且偏离主线的机制。正式实验关闭旧版动作保护层。
- 收敛曲线必须使用全部原始完整回合回报和固定间隔检查点评估，不做移动平均、指数平滑、插值或曲线拟合。
- 训练必须达到可信的自然收敛，不能仅把学习率降为 0 来制造平坦曲线。
- 正式训练只用 3 个种子，不要堆过多种子，但单个种子的训练量必须充足。
- 论文最终需要 Dual-Factor 在收敛和主要性能对比中具有合理、可复现的优势；结果必须来自真实实验，不能改图或选择性隐瞒失败结果。
- 修改环境、模板定义、奖励、隐私机制、理论结构等稳定内容前必须与用户沟通。开发调参和明确代码错误修复可继续推进，但需保留审计记录。

## 4. 关键文件

- 论文正文：`innovation_point2.md`
- 完整开发记录：`experiments/DEVELOPMENT_LOG.md`
- 当前尚未冻结的 Round 11 候选配置：`experiments/development_config_round11.yaml`
- 旧论文候选配置：`experiments/paper_config.yaml`
- 环境：`experiments/mec_env.py`
- 模型：`experiments/models.py`
- PPO 训练：`experiments/train.py`
- 一轮研究编排：`experiments/run_paper_study.py`
- 收敛检查：`experiments/check_convergence.py`
- 反事实响应：`experiments/counterfactual_response.py`
- 开发结果绘图：`experiments/plot_development_round.py`
- 单元测试：`experiments/tests.py`
- Round 11 一键脚本：`experiments/run_development_round11.ps1`

## 5. 已确认的结构与实现修改

1. Dual-Factor 已由“两 actor + 两个拟合同一回报的冗余 critic”改为“两独立 actor + 一个共享集中式 critic”。总参数 52,428；两个单智能体基线各 52,466，相差约 0.07%。
2. Dual 的两个 actor 使用共享 critic 计算的同一组 GAE。
3. 正式/候选实验关闭旧版保护层；策略观测不包含真实位置或真实 CSI。
4. `train.py` 已修复精确续训时多推进一个环境回合种子的边界错误。
5. `run_paper_study.py` 会在每个检查点评估完成后增量保存，便于中断恢复。
6. `check_convergence.py` 已能处理单方法文件，并正确识别常数尾段斜率为 0。
7. Round 11 前发现并修复 factor-wise PPO 小批次错误：旧代码的多头损失计数跨小批次累计，使后续梯度不断被额外缩小；旧代码还会在同一 epoch 重复随机抽样而遗漏其他样本。现在每个 epoch 对有效样本无重复遍历，并只按当前小批次实际动作头数求均值。
8. 当前共有 9 项测试，通过命令：

```powershell
cd "C:\Users\86151\Desktop\文件\Pred_HFL_op - ct - 副本\experiments"
py -m unittest tests.py
```

## 6. 环境参数修改及其理由

三台服务器 CPU 已由 6/7.5/9 GHz 调整为 7/7.5/8 GHz，带宽由 10/12/14 MHz 调整为 11/12/13 MHz。两类资源均值仍分别为 7.5 GHz 和 12 MHz。修改目的是消除服务器 3 同时支配 CPU 和带宽造成的模板、预算边际价值缺失，不是改变总资源水平。

该修改已经解决过 Round 10 的任务量动态响应问题，因此当前不要再次修改环境；先定位 Round 11 中动态性随训练消失的阶段。

## 7. Round 10 结果（仅开发，不进论文）

目录：`experiments/results/paper_v2/development_round10_moderate_heterogeneity`

- 训练种子 304，327,680 步；开发场景 23000--23011。
- 三种方法都完成训练。
- 终点回报：Dual -0.11614、Single-Joint -0.10843、Single-Factor -0.10630，Dual 性能失败。
- 任务量反事实响应：模板概率范围 0.41469、预算 0.07848、卸载比例 0.03420；服务器临时负载响应 0.99403，动态性通过。
- 诊断：Dual 持续改善到约 290,816 步，而学习率从 212,992 步就开始退火；Dual 末段模板选择归一化熵约 0.985，仍处于强探索状态。
- 该轮结果图在其 `figures` 子目录。

## 8. Round 11 当前状态与真实结果

目录：`experiments/results/paper_v2/development_round11_corrected_ppo`

状态：已经完整结束。三种方法均达到 524,288 步；模型、128 个检查点、原始回合回报、固定场景评估、收敛报告、反事实响应和图表都已生成。不要重复运行，除非明确需要复现实验。

候选配置：`development_config_round11.yaml`

配置 SHA-256：`C6D3B535BD8619081A607D084AC7657B21F93FF7E281850E473AD45004196C95`

训练种子 305，开发场景 24000--24011。关键参数：524,288 步、4 PPO epochs、actor/critic 初始学习率 3e-4/8e-4、65% 开始退火、90% 结束、末段保留 5% 学习率；熵由 0.012 退火到 0.002，离散头再乘 0.5。

终点均值：

| 方法 | 回报（越高越好） | 服务成本 | 时延/s | 能耗/J | 互信息/nat | 平均预算 | 最大窗口和 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single-Joint | -0.090361 | 0.143148 | 1.105837 | 0.066713 | 0.034939 | 0.472968 | 5.012049 |
| Dual-Factor | -0.093633 | 0.148278 | 1.148628 | 0.068124 | 0.034035 | 0.475882 | 4.769052 |
| Single-Factor | -0.097124 | 0.152394 | 1.180909 | 0.069891 | 0.072503 | 0.686479 | 6.707257 |

结论：Dual 已优于 Single-Factor，且互信息略优于 Single-Joint，但总体回报和服务性能仍略落后 Single-Joint，尚不满足论文期望。

收敛报告：

| 方法 | 是否通过当前平台判据 | 最后 8 点斜率/10万步 | 前后半段相对变化 |
|---|---|---:|---:|
| Dual-Factor | 否 | -0.002379 | 0.57% |
| Single-Joint | 否 | +0.015884 | 3.42% |
| Single-Factor | 是 | +0.002606，置信区间含 0 | 0.17% |

Dual 仍略有改善，Single-Joint 仍明显改善，因此不能声称三者均自然收敛。

终点反事实任务量响应：最大模板概率范围 0.04073、预算提议 0.01394、卸载比例 0.00999；服务器 2 临时负载响应 0.00161。这些值未达到此前开发预检门槛（模板与预算约 0.05、卸载比例约 0.03、服务器响应约 0.3）。剩余窗口预算响应仍然明显，但不足以替代任务负载/资源动态响应。

Round 11 图表：`experiments/results/paper_v2/development_round11_corrected_ppo/figures`

## 9. 当前阻塞点与优先下一步

当前不能启动正式三种子。两个阻塞点是：Dual 未超过 Single-Joint；Dual 与 Single-Joint 均未自然收敛；此外终点任务量和服务器负载动态响应变弱。

优先进行只读诊断，不要立刻再改环境：

1. 对 Round 11 的 Dual 中间检查点（至少 340k 退火开始附近、400k、472k 退火结束附近、500k 和终点）执行同一反事实响应，判断模板/预算/服务器响应在何时消失。
2. 将这些检查点的固定场景回报与反事实范围对应，判断问题来自熵退火、训练继续更新还是终点选择。
3. 检查 Dual 与 Single-Joint 后段检查点趋势。由于两者未收敛，不能只选最佳检查点；应设计共同、非零末段学习率的更长训练日程并从头公平训练。
4. 只有在一个全新开发种子上同时满足自然平台、Dual 主要性能优势和动态响应后，才能冻结正式配置。

如果诊断显示动态性在熵由 0.012 降低后消失，优先尝试较高的末段熵或分段熵日程，而不是修改奖励、模板或服务器参数。任何稳定内容修改仍须先与用户沟通。

## 10. 正式实验计划（尚未执行）

配置通过后再冻结为最终 `paper_config.yaml`，计算并记录 SHA-256，然后：

- 正式训练种子仅用 401、402、403。
- 三种学习方法使用相同环境交互量和共同训练日程。
- 使用未参与开发调参的确认场景，例如 40000--40029；场景编号最终冻结后不能再用于调参。
- 生成原始无平滑回合曲线、检查点曲线、终点性能、滑动窗口预算审计、隐私—服务结果和动态响应图。
- 正式结果通过后再更新论文实验结果、摘要和结论。

## 11. 论文当前状态与已知不同步项

`innovation_point2.md` 的理论主线、双 actor + 共享 critic、参数公平性和中等服务器异质性已经同步。正文没有保护层章节，也没有开发过程堆积。

但论文第 7.1 节仍描述旧的“65%--90% 降至 0、最后 10% 冻结”日程，`experiments/paper_config.yaml` 也仍是 327,680 步、8 epochs、最终学习率 0。这是有意保留的旧候选：Round 11 未通过，不能把其配置写成论文最终方案。最终配置通过后，必须同步修正论文和 `paper_config.yaml`。

论文目前还没有可信的最终实验结果段落，不能把 Round 10/11 的单开发种子数值当成正式结论。

## 12. 常用命令

查看 Round 11 图：

```powershell
explorer "C:\Users\86151\Desktop\文件\Pred_HFL_op - ct - 副本\experiments\results\paper_v2\development_round11_corrected_ppo\figures"
```

重新生成 Round 11 图（无需重新训练）：

```powershell
cd "C:\Users\86151\Desktop\文件\Pred_HFL_op - ct - 副本\experiments"
py plot_development_round.py --root results/paper_v2/development_round11_corrected_ppo
```

重新检查 Round 11 收敛：

```powershell
py check_convergence.py --input results/paper_v2/development_round11_corrected_ppo/all_checkpoint_evaluation.csv --output results/paper_v2/development_round11_corrected_ppo/convergence_report.csv
```

Round 11 一键脚本已经运行完毕，不要无意重跑：

```powershell
powershell -ExecutionPolicy Bypass -File ".\experiments\run_development_round11.ps1"
```

## 13. 结果有效性边界

- `development_round6_aborted_load_response` 明确失效，不得使用。
- Round 5、8、9、10、11 都是开发结果，不是正式论文统计。
- `experiments/results/formal` 是更早期旧结构/旧保护层相关结果，不属于当前最终方法，不能直接引用。
- 不要删除历史失败结果；它们用于审计，但不得混入论文图表。
- 不要终止与本项目无关的 Python 进程。

## 14. 给新对话助手的交接语

“请先阅读工作区根目录的 `HANDOFF_NEW_CHAT.md`，核对 Round 11 实际文件，然后继续进行中间检查点反事实诊断。不要启动正式三种子，不要修改环境或论文稳定内容，也不要平滑收敛曲线；先用已有检查点定位动态响应消失阶段，再提出下一轮最小训练日程调整。”
