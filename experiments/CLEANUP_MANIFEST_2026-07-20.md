# 实验输出清理记录（2026-07-20）

清理前项目约 1.334 GiB，其中 `experiments/results` 约 1.243 GiB。

## 完整删除的过时输出

- `experiments/results/formal`：旧结构/旧保护层正式结果，当前论文不可引用。
- `experiments/results/pilot*` 和根级 `smoke*`：早期试跑与冒烟输出。
- `experiments/results/paper_v2/development_round1` 至 `development_round9_hybrid_full_validation`：均已在 `DEVELOPMENT_LOG.md` 中总结，且明确不进入当前正式统计。
- `experiments/results/paper_v2/smoke*`：实现冒烟测试输出。
- `.edge-headless-profile`：浏览器临时缓存，不属于研究内容。

## 部分清理

- `development_round10_moderate_heterogeneity`：删除 240 个 `checkpoint_*.pt`（约 149.70 MiB）；保留最终模型、CSV、日志、反事实结果和图表。

## 完整保留

- `development_round11_corrected_ppo`：保留全部 128 个检查点和所有结果，因为下一步需要进行中间检查点反事实诊断。
- 源代码、配置、论文、交接文档、框架图和全部参考文献。

预计删除约 1,043.41 MiB。被删除目录未建立额外备份；历史结论仍保存在 `DEVELOPMENT_LOG.md` 和 `HANDOFF_NEW_CHAT.md`。
