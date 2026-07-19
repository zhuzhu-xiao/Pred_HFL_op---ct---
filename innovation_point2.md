# 滑动窗口轨迹隐私约束下的离散—连续双智能体 PPO MEC 任务卸载

## 摘要

多接入边缘计算中的持续位置发布会同时影响位置隐私、无线传输质量、服务器关联和任务完成时延。针对有限扰动区域在边界处可能出现输出支持不一致、逐时隙隐私保护难以限制连续轨迹泄露，以及模板选择、隐私预算、服务器关联和卸载比例构成混合离散—连续决策的问题，本文研究具有滑动窗口轨迹隐私约束的多用户多服务器 MEC 任务卸载。首先，在固定公共输入网格和输出网格上构造服务偏置位置发布机制，使所有输入共享严格正的公共输出支持，并在明确的位置邻接关系下给出单时隙纯度量差分隐私保证。进一步通过自适应顺序组合约束任意长度窗口内的累计隐私预算。其次，将模板选择、隐私预算、位置发布、服务器选择和卸载比例组织为同一时隙内的顺序宏动作，提出离散—连续双智能体 factor-wise PPO：离散智能体负责隐私模板和服务器动作，连续智能体负责隐私预算和卸载比例，两个智能体使用独立参数与优化器，并在训练阶段共享隐私安全的集中式价值网络。最后，在相同训练量、相同环境场景和近似匹配网络参数量的条件下，与联合概率比单智能体 PPO、factor-wise 单智能体和固定策略进行比较，从收敛性能、综合服务性能以及不同隐私预算和系统负载下的决策结果评价所提方法。

**关键词**：多接入边缘计算；位置隐私；度量差分隐私；滑动窗口预算；离散—连续双智能体；近端策略优化

## 1 引言

多接入边缘计算（Multi-access Edge Computing，MEC）通过在网络边缘部署通信与计算资源，使移动设备能够以部分或全部卸载的方式执行计算密集型任务。用户到不同 MEC 服务器的真实距离会影响无线传输速率，服务器的并发用户数会影响带宽和计算资源份额，因而位置发布、服务器选择和卸载比例之间存在直接耦合。持续公开的位置及卸载行为还可能暴露用户活动区域和移动轨迹。

位置扰动能够降低直接发布真实位置的风险，但需要同时处理三个问题。第一，若输出支持随真实位置平移或截断，不同相邻输入在边界处可能具有不重合支持，从而无法获得统一的纯差分隐私界。第二，连续发布具有时间组合效应；即使每个时隙分别满足差分隐私，窗口内的隐私损失仍会累积。第三，在多用户多服务器系统中，某个用户的服务器动作会改变其他用户的带宽和计算份额，独立逐用户决策无法准确表示同步资源外部性。

已有 MEC 隐私卸载工作已经分别研究了有限扰动区域、多服务器卸载、动态隐私预算、双智能体学习和轨迹预算。因此，本文不把“双智能体”“动态预算”或“轨迹隐私”单独表述为首次贡献，而聚焦尚未被现有参考文献同时覆盖的组合问题：具有公共严格正支持的服务感知位置发布、位置发布轨迹的滑动窗口预算，以及模板—预算—服务器—比例顺序宏动作下的离散—连续双智能体联合优化。

本文主要工作如下。

1. 构造固定公共输入域和公共输出域上的服务偏置指数机制，给出连续位置量化后的邻接半径，并证明单时隙机制满足纯度量差分隐私。进一步明确模板、预算和后续卸载动作的条件依赖关系，对完整公开转录给出滑动窗口自适应组合保证。
2. 建立含任务截止时间正部惩罚和固定公共先验互信息的统一目标。互信息只作为平均泄露优化分量，不替代最坏情况差分隐私保证；超时率作为独立 QoS 指标，不与训练中的连续超时正部混用。
3. 提出顺序耦合离散—连续双智能体 factor-wise PPO。两个智能体分别处理离散和连续动作，参数与优化器相互独立，并在集中训练阶段共享同一隐私安全价值估计；同一时隙内的服务器和卸载动作按公开任务紧迫度顺序生成，后续用户能够观测当前时隙已形成的临时服务器负载。
4. 建立统一训练量、独立验证和确认场景下的实验流程。双智能体与 actor 参数量近似匹配的单智能体使用相同环境、奖励、隐私机制、训练步数和随机场景；实验同时比较收敛性能、综合服务性能以及不同隐私预算和系统负载下的决策结果。

![滑动窗口轨迹隐私约束下的离散—连续双智能体卸载框架](framework_diagram.svg)

## 2 相关工作与本文定位

### 2.1 MEC 位置隐私与任务卸载

Wang 等提出面向单服务器和多服务器的 LPA-Offload，通过有限扰动区域和差分隐私位置发布联合生成卸载策略 [1]。Zhu 等进一步考虑卸载决策和 RSSI 侧信道攻击，通过位置模仿、功率控制和有限区域地理不可区分性误导攻击者 [2]。基于 DQN 的 DQN-DP 也研究了给定卸载成本约束下的位置扰动调度 [11]。这类机制能够控制扰动范围，但随真实位置变化的有限支持需要额外处理边界与支持差异。本文采用固定公共输出域，目标是从结构上消除相邻输入输出支持不一致的问题；相应代价是可能产生更大的位置失真，需要通过服务偏置公共先验缓解。

### 2.2 动态预算与双智能体学习

Min 等使用双时间尺度双智能体联合优化扰动区域、隐私预算和卸载比例 [3]，因此动态预算和双智能体本身不是本文的新颖点；分层或并行多智能体网络也已被用于 MEC 混合动作资源管理 [9]。本文与上述工作的区别在于：两个智能体按动作类型而非时间尺度分解，并在同一时隙内按照模板、预算、位置发布、服务器和卸载比例的条件依赖关系形成顺序宏动作，从而分别处理离散决策与连续决策，同时保留二者在同一任务卸载过程中的协同关系。

### 2.3 连续发布与轨迹隐私

Li 等指出逐事件扰动不足以抵抗轨迹重构攻击，并基于 w-event differential privacy 为卸载比例流提出滑动窗口预算分配机制 OffloadingBD [4]。因此，本文不把滑动窗口预算作为独立创新，而把它应用于公共位置发布转录，并与多服务器顺序卸载联合建模。Pang 等的 OffloadingGuard 为在线扰动卸载比例提供严格差分隐私保证 [5]。本文保护的是公开位置，卸载动作只有在完全依赖已发布位置和非敏感状态时才能作为差分隐私后处理。

### 2.4 公共域指数位置机制

地理不可区分性和 LDGI 已经在公共位置域上使用指数机制或概率矩阵 [6]，因此本文机制在数学上属于带非均匀公共基准测度的指数机制，而不是全新的差分隐私基本机制。本文的具体贡献是将与真实用户位置无关的服务偏置分布嵌入公共支持机制，并分析模板索引、动态预算、服务器动作和卸载比例共同公开时的条件隐私保证。

### 2.5 截止时间与混合动作学习

任务截止时间正部 \(\max(T-T^{\max},0)\) 已被用于迁移辅助卸载的强化学习奖励 [8]，PEACE 等工作也考虑了截止时间和长期隐私—服务成本 [10]。本文使用该正部惩罚直接区分按时与超时任务，但不将其单独列为算法创新。本文的学习重点是比较分动作头概率比与标准联合概率比在四因子混合宏动作上的稳定性。

## 3 系统模型

### 3.1 时隙、任务与服务器

考虑用户集合 \(\mathcal N=\{1,\ldots,N\}\) 和 MEC 服务器集合 \(\mathcal M=\{1,\ldots,M\}\)。在时隙 \(t\)，令 \(A_i(t)\in\{0,1\}\) 表示用户 \(i\) 是否产生任务。活动任务写为

\[
\mathcal J_i(t)=\{D_i(t),c_i(t),T_i^{\max}(t)\},
\]

其中 \(D_i(t)\) 为输入数据量，\(c_i(t)\) 为单位比特所需 CPU 周期数，\(T_i^{\max}(t)\) 为最大可接受完成时延。无任务时令 \(D_i(t)=0\)，不发布位置、不消耗隐私预算，也不计入活动任务 QoS 分母。实验固定 \(T_i^{\max}(t)=6\ \mathrm{s}\)，但所有公式仍保留任务索引，以便扩展到异构截止时间。

服务器 \(m\) 在时隙 \(t\) 提供总带宽 \(B_m(t)\) 和总计算能力 \(F_m(t)\)。所有用户基于同一时隙开始状态生成动作；最终服务器动作确定后统一结算资源，不按用户编号改变物理环境时间。

### 3.2 通信、计算与能耗

用户 \(i\) 到服务器 \(m\) 的真实距离为 \(d_{i,m}^{\mathrm{real}}(t)\)。可信结算层使用

\[
h_{i,m}^{\mathrm{real}}(t)=h_0
\max\{d_{i,m}^{\mathrm{real}}(t),d_{\min}\}^{-\kappa}
\]

和

\[
R_{i,m}^{\mathrm{real}}(t)=B_{i,m}(t)
\log_2\!\left(1+\frac{P_i^{\mathrm{tx}}h_{i,m}^{\mathrm{real}}(t)}
{N_0B_{i,m}(t)}\right)
\]

计算真实上传速率。真实位置、真实距离和真实 CSI 仅由可信环境用于结算，不进入 actor 或 critic 的观测。

令 \(\alpha_i(t)\in[0,1]\) 为卸载比例。本地计算时延与能耗为

\[
T_i^{\mathrm{loc}}(t)=
\frac{(1-\alpha_i(t))D_i(t)c_i(t)}{f_i^{\mathrm{loc}}},
\]

\[
E_i^{\mathrm{loc}}(t)=
\kappa_i(f_i^{\mathrm{loc}})^2(1-\alpha_i(t))D_i(t)c_i(t).
\]

若选择服务器 \(m\)，上传与边缘计算时延为

\[
T_{i,m}^{\mathrm{up}}(t)=\frac{\alpha_i(t)D_i(t)}
{R_{i,m}^{\mathrm{real}}(t)},\qquad
T_{i,m}^{\mathrm{edge}}(t)=\frac{\alpha_i(t)D_i(t)c_i(t)}
{f_{i,m}^{\mathrm{edge}}(t)}.
\]

令 \(a_i^d(t)\in\{0,1,\ldots,M\}\) 为执行节点，0 表示完全本地执行。任务完成时延为

\[
T_i(t)=
\begin{cases}
D_i(t)c_i(t)/f_i^{\mathrm{loc}}, & a_i^d(t)=0,\\
\max\{T_i^{\mathrm{loc}}(t),
T_{i,m}^{\mathrm{up}}(t)+T_{i,m}^{\mathrm{edge}}(t)\},
& a_i^d(t)=m.
\end{cases}
\]

总能耗为

\[
E_i(t)=E_i^{\mathrm{loc}}(t)+
\mathbb I[a_i^d(t)>0]P_i^{\mathrm{tx}}T_{i,a_i^d(t)}^{\mathrm{up}}(t).
\]

### 3.3 同步等份资源分配

令

\[
n_m(t)=\sum_i\mathbb I[a_i^d(t)=m].
\]

为避免 \(n_m(t)=0\) 时除零，对选择服务器 \(m\) 的用户定义

\[
B_{i,m}(t)=\frac{B_m(t)}{n_m(t)},\qquad
f_{i,m}^{\mathrm{edge}}(t)=\frac{F_m(t)}{n_m(t)},
\quad n_m(t)>0,
\]

未选择该服务器的用户对应资源均为 0。于是每个服务器的带宽和计算资源总和分别不超过 \(B_m(t)\) 和 \(F_m(t)\)。

### 3.4 威胁模型与保护范围

本文保护对象是应用层位置发布接口。honest-but-curious 观察者能够看到模板索引、隐私预算、公开位置、服务器关联和卸载比例，但不能直接读取真实位置、真实距离或真实 CSI。任务属性和服务器资源被视为公开条件变量。若无线接入方能够直接利用 RSSI、CSI、精确上传持续时间或其他物理层观测定位用户，则仅靠应用层差分隐私发布不足以提供端到端位置隐私，需要结合功率控制、匿名化或物理层隐私机制 [2]。本文不对该更强攻击面作保证。

策略在独立仿真轨迹上离线训练，确认实验及预期部署阶段均冻结参数；可信结算得到的真实时延、能耗和训练回报不进入公开转录。若在真实系统中利用这些私有反馈在线更新并公开模型参数，则模型更新本身可能形成额外侧信道，不能直接沿用本文的转录隐私结论，而需为参数更新另行引入隐私训练或可信执行边界。

## 4 公共支持位置发布与轨迹预算

### 4.1 公共网格与量化邻接

令 \(\mathcal X\) 和 \(\mathcal Z\) 分别为固定公共输入和输出网格。连续位置 \(l\) 由最近邻量化为 \(Q(l)\in\mathcal X\)。若连续位置邻接关系定义为

\[
\|l-l'\|_2\le\Delta,
\]

方形网格步长为 \(h\)，则每个点的最大量化误差为 \(h/\sqrt2\)，从而

\[
\|Q(l)-Q(l')\|_2\le
\Delta_{\mathrm{eff}}=\Delta+\sqrt2h.
\]

实验区域为 \(500\ \mathrm{m}\times500\ \mathrm{m}\)，每个坐标轴取 9 个网格点，故 \(h=62.5\ \mathrm{m}\)。取 \(\Delta=25\ \mathrm{m}\)，得到 \(\Delta_{\mathrm{eff}}\approx113.388\ \mathrm{m}\)。

### 4.2 服务偏置公共基准分布

对模板 \(k\in\mathcal K\)，定义

\[
q_k(z)=\frac{\exp[-\beta_k d_{\mathrm{srv}}(z)/s_q]}
{\sum_{z'\in\mathcal Z}\exp[-\beta_k d_{\mathrm{srv}}(z')/s_q]},
\]

其中 \(d_{\mathrm{srv}}(z)\) 是公共输出点到最近服务器的距离，\(s_q>0\) 为公共尺度。本文使用 \(\beta_k\in\{0,0.8,2.0\}\)，分别称为 neutral、service-balanced 和 service-focused。有限网格上每个 \(q_k(z)>0\)，且 \(q_k\) 只依赖公共拓扑，不依赖用户真实位置。

给定预算 \(\epsilon\)，位置发布矩阵为

\[
M_k(z\mid x;\epsilon)=
\frac{q_k(z)\exp[-\epsilon d(x,z)/(2\Delta_{\mathrm{eff}})]}
{\sum_{z'\in\mathcal Z}q_k(z')
\exp[-\epsilon d(x,z')/(2\Delta_{\mathrm{eff}})]}.
\]

### 4.3 单时隙纯度量差分隐私

**命题 1（单时隙隐私）**：对任意模板 \(k\)、任意相邻量化输入 \(d(x,x')\le\Delta_{\mathrm{eff}}\) 和任意 \(z\in\mathcal Z\)，有

\[
\frac{M_k(z\mid x;\epsilon)}{M_k(z\mid x';\epsilon)}
\le \exp\!\left(\epsilon\frac{d(x,x')}{\Delta_{\mathrm{eff}}}\right)
\le e^\epsilon.
\]

**证明**：由三角不等式，未归一化指数项的比值不超过
\(\exp[\epsilon d(x,x')/(2\Delta_{\mathrm{eff}})]\)。对两个归一化常数逐项应用相同界，得到另一个相同因子。二者相乘得到所述结论。由于所有输入共享严格正公共支持，不存在分母为零或仅一侧概率为零的输出，故 \(\delta=0\)。证毕。

当 \(\epsilon=0\) 时，\(M_k(z\mid x;0)=q_k(z)\)，输出与真实输入独立。

### 4.4 完整公开转录的条件隐私

单时隙公开转录记为

\[
Y_i(t)=\{k_i(t),\epsilon_i(t),z_i(t),a_i^d(t),\alpha_i(t)\}.
\]

令 \(H_t\) 表示时隙 \(t\) 前的公开历史。本文要求：

1. 部署策略参数在受保护轨迹产生前已经冻结，且与该真实轨迹独立；
2. \(k_i(t)\) 和 \(\epsilon_i(t)\) 在给定 \(H_t\)、任务属性和公共资源后不读取当前真实位置；
3. \(z_i(t)\) 由 \(M_{k_i(t)}(\cdot\mid Q(l_i(t));\epsilon_i(t))\) 生成；
4. \(a_i^d(t)\) 和 \(\alpha_i(t)\) 只读取 \(z_i(t)\) 及非敏感公开变量。

于是，在给定公开条件变量后，模板和预算选择不增加当前位置的隐私损失，后续服务器与卸载动作属于差分隐私后处理。该结论不意味着任务属性本身受到保护；若任务到达或任务大小也被视为位置敏感信息，必须扩大邻接定义并重新设计机制。

### 4.5 滑动窗口轨迹预算

对每个用户设置长度为 \(\ell\) 的滑动窗口：

\[
\sum_{\tau=t-\ell+1}^{t}\epsilon_i(\tau)\le\bar\epsilon_i.
\]

执行预算由

\[
\epsilon_i(t)=\min\{u_i^\epsilon(t)\epsilon_{\max},
b_i^{\mathrm{rem}}(t)\},
\]

其中

\[
b_i^{\mathrm{rem}}(t)=
\max\left\{0,\bar\epsilon_i-
\sum_{\tau=t-\ell+1}^{t-1}\epsilon_i(\tau)\right\}.
\]

这里使用小写 \(b_i^{\mathrm{rem}}\) 表示隐私预算，避免与带宽 \(B_m\) 混淆。由差分隐私的自适应顺序组合 [7]，任意长度不超过 \(\ell\) 的连续窗口满足 \((\bar\epsilon_i,0)\) 的窗口轨迹隐私。

具体地，给定相同的任务属性、公共资源和窗口前公开历史，若两条长度不超过 \(\ell\) 的候选轨迹在每个对应活动时隙均满足 \(d(Q(l_i(\tau)),Q(l'_i(\tau)))\le\Delta_{\mathrm{eff}}\)，则由条件概率链式分解、命题 1 和自适应组合，有

\[
\log\frac{\Pr(Y_{i,t-\ell+1:t}\mid l_{i,t-\ell+1:t})}
{\Pr(Y_{i,t-\ell+1:t}\mid l'_{i,t-\ell+1:t})}
\le \sum_{\tau=t-\ell+1}^{t}\epsilon_i(\tau)
\le\bar\epsilon_i.
\]

因此这里的“轨迹邻接”是上述逐时隙量化距离受限的窗口邻接，而不是任意两条相距无限远的轨迹。该定义也不同于整条无限轨迹的用户级差分隐私，本文不作后者保证。

### 4.6 平均泄露诊断

在固定公共先验 \(p_X(x)\) 下，定义

\[
p_Z(z\mid k,\epsilon)=\sum_xp_X(x)M_k(z\mid x;\epsilon),
\]

\[
I(X;Z\mid k,\epsilon)=
\sum_{x,z}p_X(x)M_k(z\mid x;\epsilon)
\log\frac{M_k(z\mid x;\epsilon)}{p_Z(z\mid k,\epsilon)}.
\]

实验使用均匀公共先验，互信息单位为 nat。它只描述该先验下的单时隙平均泄露，不替代命题 1 的最坏情况保证，也不能单独评价序列重构攻击。轨迹攻击评估作为后续扩展单独讨论。

## 5 优化目标

定义归一化服务成本

\[
C_i(t)=\lambda_T\frac{T_i(t)}{T_{\mathrm{ref}}}
+(1-\lambda_T)\frac{E_i(t)}{E_{\mathrm{ref}}}.
\]

截止时间正部为

\[
\rho_i^D(t)=[T_i(t)-T_i^{\max}(t)]_+,
\]

含超时惩罚的服务成本为

\[
C_i^D(t)=C_i(t)+\lambda_T\frac{\rho_i^D(t)}{T_{\mathrm{ref}}}.
\]

单时隙回报为

\[
r(t)=-\left[
\frac1N\sum_iA_i(t)
\left(C_i^D(t)+\lambda_I\frac{I_i(t)}{\log|\mathcal Z|}\right)
\right].
\]

优化目标为最大化期望折扣回报

\[
\max_\pi\ \mathbb E_\pi\left[\sum_{t=0}^{T-1}\gamma^t r(t)\right]
\]

并满足预算、动作支持和资源约束。训练中的连续正部 \(\rho_i^D\) 与评估超时率

\[
\widehat\rho(\pi)=
\frac{\sum_{t,i}A_i(t)\mathbb I[T_i(t)>T_i^{\max}(t)]}
{\sum_{t,i}A_i(t)}
\]

是不同量，分别报告。

## 6 顺序耦合离散—连续双智能体 PPO

### 6.1 同时隙宏动作顺序

同一物理时隙内环境时间不推进，宏动作按

\[
k_i(t)\rightarrow\epsilon_i(t)\rightarrow z_i(t)
\rightarrow a_i^d(t)\rightarrow\alpha_i(t)
\]

生成。模板和预算对所有活动用户首先产生；服务器和卸载比例再按公开紧迫度

\[
u_i^{\mathrm{urg}}(t)=
\frac{D_i(t)c_i(t)}{T_i^{\max}(t)f_i^{\mathrm{loc}}}
\]

从高到低顺序生成。每选定一个服务器，就更新当前时隙临时负载 \(\tilde n_m(t)\)，供后续用户观测。该顺序只用于动作生成，真实带宽和计算资源仍在收齐全部动作后按第 3.3 节同步结算。

### 6.2 隐私安全状态

预算动作前的基础状态包含：任务到达、归一化数据量、计算强度、截止时间、剩余窗口预算、最近 \(\ell-1\) 个预算、公共服务器带宽和算力、上一时隙服务器负载、活动任务比例及平均工作量。模板状态使用基础状态；预算状态再加入模板 one-hot。位置发布后，服务器状态加入公开位置坐标、到各服务器的公开距离以及当前临时负载；卸载比例状态再加入所选服务器 one-hot。

所有 actor 和 critic 均不读取真实位置或真实 CSI。服务器带宽与算力分别按各自参考值归一化后进入网络，本文不再对 bit/s 与 cycle/s 的原始数值直接求调和平均。

### 6.3 双智能体策略

离散智能体参数为 \(\theta_d\)，连续智能体参数为 \(\theta_c\)，二者具有独立编码器和优化器：

\[
k_i(t)\sim\pi_{\theta_d}^{k}(\cdot\mid s_i^k(t)),\qquad
a_i^d(t)\sim\pi_{\theta_d}^{d}(\cdot\mid s_i^d(t)),
\]

\[
u_i^\epsilon(t)\sim\mathrm{Beta}(p_i^\epsilon,q_i^\epsilon),\qquad
u_i^\alpha(t)\sim\mathrm{Beta}(p_i^\alpha,q_i^\alpha).
\]

Beta 参数由 softplus 后加正常数得到，保证大于 1。无任务动作和选择本地执行后的卸载比例动作均被掩码，不进入对应 log-probability、熵和 actor loss。

两个 actor 在集中训练阶段共享一个只含隐私安全联合观测的价值网络 (V_\phi(s_t^g))。该 critic 估计统一回报并生成同一组 GAE，分别用于离散 actor 和连续 actor 的策略更新；两个 actor 的编码器、动作头和优化器仍相互独立。部署时只执行两个 actor，集中式 critic 不参与决策。这一结构属于集中训练、分散执行的双智能体方法。

### 6.4 Factor-wise PPO

本文以标准 PPO 的裁剪代理目标为基础 [12]，但不把混合宏动作的四个条件概率比先相乘再统一裁剪，而是按动作因子分别构造代理目标。

对动作因子 \(j\in\{k,\epsilon,d,\alpha\}\)，定义

\[
r_{i,t}^j(\theta)=
\frac{\pi_\theta^j(a_{i,t}^j\mid s_{i,t}^j)}
{\pi_{\theta_{\mathrm{old}}}^j(a_{i,t}^j\mid s_{i,t}^j)}.
\]

有效动作掩码为 \(m_{i,t}^j\)。分因子裁剪目标为

\[
L_j(\theta)=\frac{1}{\sum_{i,t}m_{i,t}^j}
\sum_{i,t}m_{i,t}^j
\min\left(
r_{i,t}^jA_t,
\operatorname{clip}(r_{i,t}^j,1-\varepsilon_c,1+\varepsilon_c)
A_t
\right),
\]

其中 (A_t) 由共享 critic 对统一回报计算得到，并由同一时隙内所有有效动作因子共同使用。该目标不等价于把四个概率比相乘后统一裁剪的标准单策略 PPO。

## 7 实验设计

### 7.1 环境与参数

仿真包含 \(N=6\) 个用户、\(M=3\) 个服务器和每回合 64 个时隙。区域大小为 \(500\ \mathrm{m}\times500\ \mathrm{m}\)，用户按截断高斯随机游走移动。任务到达由双状态 Markov 负载控制，低、高状态的到达概率分别为 0.35 和 0.85。任务数据量为 \(0.8\)--\(7\) Mbit，单位比特计算需求为 800--1500 cycles/bit；本地 CPU 为 0.8 GHz，三台服务器基准算力分别为 7、7.5 和 8 GHz，基准带宽分别为 11、12 和 13 MHz。该设置保持原配置的平均服务器算力与平均带宽不变，同时避免单台服务器在两类资源上形成绝对支配；服务器瞬时资源仍叠加公共负载状态和对数正态扰动。

隐私窗口长度 \(\ell=10\)，总预算 \(\bar\epsilon=9\)，单时隙最大预算 \(\epsilon_{\max}=1.5\)。回报权重为 \(\lambda_T=0.65\)、\(\lambda_I=0.18\)。训练使用 \(\gamma=0.98\)、GAE [13] 参数 0.95 和 PPO 裁剪参数 0.2。actor 与 critic 的初始学习率分别为 \(3\times10^{-4}\) 和 \(8\times10^{-4}\)：前 65% 训练量保持不变，在 65%--90% 区间线性降至 0，最后 10% 使用冻结参数继续记录原始随机回合回报，并在固定场景上检查性能平台。学习率、批量大小和熵系数仅在开发场景上选择；正式配置冻结后，各学习方法使用完全相同的环境交互量和学习率日程。

### 7.2 对比方法

1. **Dual-Factor PPO（本文方法）**：离散和连续智能体具有独立 96-96 隐藏层编码器和独立优化器，共享一个集中式 critic，并按动作头分别裁剪。
2. **Single-Joint PPO**：单个 142-142 隐藏层编码器产生四个动作头，将有效动作的 log-probability 相加形成联合概率比并统一裁剪。
3. **Single-Factor PPO**：与 Single-Joint 使用相同单编码器，但采用与本文相同的分动作头裁剪，用于区分“双智能体分解”和“factor-wise 更新”的作用。
4. **Fixed-Grid**：在 3 个模板和 \(\epsilon\in\{0.3,0.6,0.9,1.2,1.5\}\) 的完整网格上，用开发场景选择固定模板与固定名义预算；服务器和卸载比例由只使用公开位置、任务与资源状态的确定性启发式策略给出。

Dual-Factor 的两个 actor 共含 27,947 个参数，两个单智能体 actor 均含 27,985 个参数；三种方法使用相同结构、共 24,481 个参数的集中式 critic。因此 Dual-Factor 总参数量为 52,428，两个单智能体均为 52,466，相差 38 个参数（约 0.07%），策略容量与总参数量均近似匹配。

### 7.3 训练、收敛与确认协议

开发阶段只使用预先划分的开发场景选择超参数、训练长度和固定网格。正式配置冻结后，三种学习方法分别使用 3 个独立训练种子，并在每个训练种子内共享环境随机数序列。训练至少进行 \(10^5\) 个环境时隙；若固定间隔检查点评估尚未进入平台期，则继续训练，而不以预设的短步数截断。平台期判据在实验前固定为：最近 8 个检查点的回报线性斜率置信区间包含 0，且前后各 4 个检查点均值的相对改善不超过 1%。所有方法按同一判据和相同最大训练量执行。

收敛图直接记录每个完整回合的原始回报，并同时报告固定检查点在共同开发场景上的原始评估回报；两类曲线均不使用移动平均、指数平滑或曲线拟合。模型和配置确定后，在未参与调参、检查点选择和基线选择的确认场景上评估。主要统计单位为训练种子：先对每个训练种子的确认场景求均值，再对相同训练种子下的方法差值作配对报告。由于正式训练只有 3 个种子，正文以逐种子结果、均值和范围为主，不把小样本显著性检验作为核心证据。

### 7.4 评价内容

实验围绕同一优化问题报告四类结果：训练收敛性；确认场景上的统一回报、服务成本、时延、能耗和超时率；不同任务负载、服务器资源与总隐私预算下的性能稳健性；固定反事实状态下模板概率、预算均值、服务器选择和卸载比例对负载、资源及窗口剩余预算变化的响应。隐私侧同时报告平均执行预算、位置失真、互信息和最大窗口预算和。动态决策响应只用于解释策略如何完成联合决策，不作为独立研究主线。

### 7.5 正确性审计

实验前执行以下不变量检查：

1. 对 \(\epsilon\in\{0,0.3,0.9,1.5\}\) 和全部模板穷举相邻网格输入，验证最大 log-ratio 不超过 \(\epsilon\)；
2. 任意用户的长度 10 窗口预算和不超过 9；
3. 任意服务器的用户资源份额和不超过其总带宽与总算力；
4. actor、critic 的函数签名及观测张量不包含真实位置、真实距离或真实 CSI；
5. 所有方法使用相同的训练量、场景种子、检查点频率和评估协议。

## 8 局限性

本文的隐私保证针对冻结策略下的应用层公开位置转录，不覆盖 RSSI、CSI 等物理侧信道，也不覆盖利用真实私有反馈在线更新模型时可能产生的参数泄露。互信息用于度量平均单时隙泄露，不能替代序列级轨迹重构攻击评估。公共输出域会增加远距离位置发布的可能性，网格分辨率和模板先验需要针对部署区域重新校准。当前等份资源分配用于隔离混合卸载决策的影响，尚未把带宽和 CPU 份额纳入动作空间。仿真结果也不能直接替代真实无线测试床验证。

## 9 结论

本文研究滑动窗口轨迹隐私约束下的多用户多服务器 MEC 联合卸载。公共支持位置机制在固定输出域上提供单时隙纯度量差分隐私，并通过滑动窗口投影限制连续位置发布的累计预算。在此基础上，离散智能体联合选择隐私模板和 MEC 服务器，连续智能体联合选择隐私预算和卸载比例；两个智能体按同一时隙内的条件依赖顺序协同完成混合动作决策，并采用 factor-wise PPO 更新。实验将依据统一训练量、原始无平滑收敛曲线和独立确认场景，比较该方法与联合概率比单智能体、分因子单智能体及固定策略的收敛和综合性能。

## 参考文献

[1] Z. Wang, Y. Sun, D. Liu, J. Hu, X. Pang, Y. Hu, and K. Ren, “Location Privacy-Aware Task Offloading in Mobile Edge Computing,” *IEEE Transactions on Mobile Computing*, vol. 23, no. 3, pp. 2269–2283, 2024, doi: 10.1109/TMC.2023.3254553.

[2] J. Zhu, L. Zhao, J. Zhou, H. Cai, and F. Xiao, “Do as the Romans Do: Location Imitation-Based Edge Task Offloading for Privacy Protection,” *IEEE Transactions on Mobile Computing*, vol. 24, no. 4, pp. 3456–3472, 2025, doi: 10.1109/TMC.2024.3509418.

[3] M. Min, P. Zhang, Y. Zhang, W. Kuang, H. Zhang, S. Li, D. Niyato, and Z. Han, “Personalized Location Privacy-Aware Task Offloading: A Dual-Agent DRL Approach,” *IEEE Transactions on Mobile Computing*, vol. 25, no. 4, pp. 5824–5838, 2026, doi: 10.1109/TMC.2025.3634361.

[4] J. Li, W. Ou, B. Ouyang, S. Ye, L. Zeng, L. Chen, and X. Chen, “Revisiting Location Privacy in MEC-Enabled Computation Offloading,” *IEEE Transactions on Information Forensics and Security*, vol. 20, pp. 4396–4407, 2025, doi: 10.1109/TIFS.2025.3558593.

[5] X. Pang, Z. Wang, J. Li, R. Zhou, J. Ren, and Z. Li, “Towards Online Privacy-Preserving Computation Offloading in Mobile Edge Computing,” in *Proc. IEEE INFOCOM*, 2022, pp. 1179–1188, doi: 10.1109/INFOCOM48880.2022.9796748.

[6] Y. Zhu, Y. Hong, Q. Xue, X. Lan, Y. Zhang, and Y. Xiang, “LDGI: Location-Discriminative Geo-Indistinguishability for Location Privacy,” *IEEE Transactions on Knowledge and Data Engineering*, vol. 37, no. 3, pp. 1282–1293, 2025, doi: 10.1109/TKDE.2024.3522320.

[7] C. Dwork and A. Roth, *The Algorithmic Foundations of Differential Privacy*. Hanover, MA, USA: Now Publishers, 2014.

[8] X. Zhang, C. Wang, Y. Zhu, J. Cao, and T. Liu, “Multi-Agent Deep Reinforcement Learning With Trajectory Prediction for Task Migration-Assisted Computation Offloading,” *IEEE Transactions on Mobile Computing*, vol. 24, no. 7, pp. 5839–5856, 2025, doi: 10.1109/TMC.2025.3539945.

[9] S. Liu, Y. Xu, X. Wang, W. Li, G. Li, Y. Li, Y. Gong, and X. Zhang, “Distributed Resource Management and Task Scheduling in MEC Networks Against Intelligent Eavesdropping Jammer,” *IEEE Transactions on Communications*, vol. 73, no. 5, pp. 3364–3379, 2025, doi: 10.1109/TCOMM.2024.3487525.

[10] X. He, R. Jin, and H. Dai, “PEACE: Privacy-Preserving and Cost-Efficient Task Offloading for Mobile-Edge Computing,” *IEEE Transactions on Wireless Communications*, vol. 19, no. 3, pp. 1814–1824, 2020, doi: 10.1109/TWC.2019.2958091.

[11] G. Zhang, J. Du, X. Yuan, and K. Zhang, “Differential Privacy-Based Location Privacy Protection for Edge Computing Networks,” *Electronics*, vol. 13, no. 17, Art. no. 3510, 2024, doi: 10.3390/electronics13173510.

[12] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, “Proximal Policy Optimization Algorithms,” arXiv:1707.06347, 2017.

[13] J. Schulman, P. Moritz, S. Levine, M. I. Jordan, and P. Abbeel, “High-Dimensional Continuous Control Using Generalized Advantage Estimation,” in *Proc. International Conference on Learning Representations (ICLR)*, 2016.
