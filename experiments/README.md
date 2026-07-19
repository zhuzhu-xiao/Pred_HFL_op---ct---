# 可复现的轨迹隐私 MEC 卸载实验

本目录对应 `innovation_point2.md` 的仿真与学习流程。当前论文方法不包含动作保护层；`results/formal` 中早期短训练文件只作为历史开发产物，不属于当前论文结果。当前正式输出统一写入 `results/paper_v2`。

实验不变量如下：

- 真实位置只进入本地位置发布机制和可信物理结算，actor 与 critic 不读取真实位置、真实距离或真实 CSI；
- 公共位置机制具有严格正的共同输出支持，并通过穷举 log-ratio 审计；
- 隐私动作投影到长度 10、总预算 9 的滑动窗口；
- Dual-Factor、Single-Joint 和 Single-Factor 使用相同环境、奖励、训练步数与随机场景；
- 单智能体隐藏层为 142-142，actor 参数量与 Dual-Factor 仅差约 0.14%；
- 正式训练仅使用 3 个训练种子，所有收敛图直接绘制原始回合或原始检查点数据，不进行平滑。

快速检查：

```powershell
py -m pip install -r requirements.txt
py -m unittest -v tests.py
py train.py --algorithm dual --seed 1 --config paper_config.yaml --output results/smoke_dual --no-shield --steps 2048
```

当前实验流程：

```powershell
# 开发场景上的固定网格选择
py select_fixed_grid.py --config paper_config.yaml --seeds 21000:21020 --output results/paper_v2/fixed_grid_validation.csv

# 三种学习方法的正式训练与检查点评估
py run_paper_study.py --config paper_config.yaml --output results/paper_v2/formal --train-seeds 401,402,403 --evaluation-seeds 20000:20012 --evaluation-label development --workers 3

# 配置冻结后的未见确认场景（固定策略名称以固定网格选择结果为准）
py evaluate_final_models.py --config paper_config.yaml --models-root results/paper_v2/formal --train-seeds 401,402,403 --confirmation-seeds 40000:40030 --fixed-method fixed_k0_e0.3 --output results/paper_v2/formal/all_confirmation.csv
```

调试、失效运行和配置选择依据记录在 `DEVELOPMENT_LOG.md`，不写入论文正文。每个训练目录中的 `episode_returns.csv` 保存逐回合原始回报，`checkpoint_evaluation.csv` 保存逐检查点原始开发场景评估；`max_window_sum` 审计“前 9 次发布加当前发布”的完整长度 10 窗口。
