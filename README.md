# marriage-search-game

> 搜索理论在婚恋场景的可视化 ── 基于连续时间最优停止理论的择偶决策模型

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 在线访问

🔗 **[Streamlit Demo](https://marriage-search-game-ygmuaeouhobodvc6efawhv.streamlit.app/)**

> 部署平台:Streamlit Community Cloud (国内访问可能需要科学上网)

---

## 项目简介

在婚恋择偶中,个体面临一个序贯决策问题:每遇到一个潜在伴侣,都要在「接受、终止搜索」与「拒绝、继续等待」之间选择。这个决策没有第二次机会——拒绝意味着永远拒绝,接受意味着搜索结束。

这个问题在数学上属于**最优停止问题 (Optimal Stopping Problem)**。其核心洞察是:存在一个**保留质量 (reservation quality)**,即一个随年龄变化的阈值——遇到的对象超过该阈值就接受、低于则继续等待。

本项目以连续时间随机搜索模型为框架,演示在不同参数下,这个保留质量曲线如何变化,以及它如何在群体层面上塑造结婚率、平均结婚年龄、配偶质量等可观察的统计量。其数学骨架最早由 Lippman 和 McCall (1976) 在劳动力市场搜索的语境下提出,后由 Burdett 和 Coles (1997) 推广到婚恋匹配——本项目实现的是单代理简化版。

一些常见的恋爱叙事——例如「年纪越大越不挑」、「选择越多反而越难定下来」——都可以在这个数学框架内得到精确刻画。

---

## 功能预览

![应用预览](screenshots/preview.png)

---

## 本地运行

### 环境要求

- Python 3.9 或更高
- pip

### 安装与启动

```bash
# 1. 克隆仓库
git clone https://github.com/EddieR314/marriage-search-game.git
cd marriage-search-game

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动应用
streamlit run app.py
```

启动后浏览器自动打开 `http://localhost:8501`。

### 跑测试

数学核心部分有完整的单元测试覆盖:

```bash
pip install pytest
python -m pytest test_mdp.py -v
```

预期输出:**16 passed**。

---

## 项目结构

```
marriage-search-game/
├── mdp.py              # 数学核心 (Bellman 求解 + 模拟器)
├── test_mdp.py         # 单元测试 (16 个测试用例)
├── app.py              # Streamlit 可视化应用
├── requirements.txt    # Python 依赖
├── packages.txt        # 系统依赖 (Linux 中文字体)
└── README.md
```

---

## 数学模型概要

本项目实现的是连续时间、单代理的最优停止问题,配合泊松到达过程与截断正态分布的对象质量。

- **状态空间**: 年龄 a ∈ [a_min, a_max]
- **决策**: 接受 (终止) 或拒绝 (继续等待)
- **到达过程**: 潜在伴侣按速率 λ 的泊松过程到达
- **质量分布**: q ~ TruncNorm(μ, σ²) 截断到 [0, 1]
- **奖励**: 接受质量 q 的对象,终身效用 = q · (a_max − a)
- **折扣**: 连续时间折扣率 ρ

**连续时间 Bellman 方程**:

ρ · V(a) − V'(a) = λ · E[max(q · (a_max − a) − V(a), 0)]

边界: V(a_max) = 0

**保留质量**: 在年龄 a 的决策临界质量 q*(a) 满足 q*(a) · (a_max − a) = V(a)

**数值方法**: 年龄网格离散化,逆向欧拉法递推求解 V(a)

**关键性质**: 在弱条件下,保留质量曲线 q*(a) 单调递减——年龄越大、剩余时间越少、等待的期权价值越低。这是「年纪大了就不挑」在数学上的精确表述。

---

## 路线图

- [x] **v1.0**: 单代理连续时间最优停止,截断正态分布质量
- [ ] **v1.5**: 中英文双语切换
- [ ] **v2**: 双代理匹配 (双方均有保留质量,Burdett-Coles 类型)
- [ ] **v3**: 动态质量分布 (年龄越大、市场对你的吸引力变化)
- [ ] **v4**: 多维质量空间 (性格、外貌、经济基础等多个维度)

---

## 模型局限

这个模型有意做了大量简化,用最干净的数学结构呈现核心机制。**它不是恋爱建议工具**。

主要简化包括:

- 单方决策——现实中匹配是双向的 (被追求方也有保留质量)
- 对象一旦拒绝即「消失」——现实中可能复联
- 质量是一维标量——现实中是多维 (性格、价值观、外貌、经济基础等)
- 质量分布静态——现实中市场会因年龄变化 (20 岁的市场和 35 岁的市场不同)
- 完全理性、风险中性——现实中存在情感、偏见、损失厌恶

详细的局限分析见应用内「模型局限」面板。

---

## 参考文献

1. **Lippman, S. A., & McCall, J. J. (1976).** "The Economics of Job Search: A Survey." *Economic Inquiry* 14(2): 155-189.

2. **Burdett, K., & Coles, M. G. (1997).** "Marriage and Class." *Quarterly Journal of Economics* 112(1): 141-168.

3. **Stigler, G. J. (1961).** "The Economics of Information." *Journal of Political Economy* 69(3): 213-225.

4. **Mortensen, D. T. (1986).** "Job Search and Labor Market Analysis." In *Handbook of Labor Economics* Vol. 2. (Mortensen 因相关研究于 2010 年获诺贝尔经济学奖)

---

## 免责声明

本项目为应用数学专业本科生的兴趣作品。模型采用大量简化假设 (单方决策、一维质量、连续到达、完全理性),旨在演示搜索理论对现实场景的解释力,**不构成任何婚恋建议**。

模型的局限性详见应用内「模型局限」面板。

---

## 相关项目

- [dating-signaling-game](https://github.com/EddieR314/dating-signaling-game) — Spence 信号博弈在恋爱场景的可视化 (v1)

---

## 许可证

MIT License
