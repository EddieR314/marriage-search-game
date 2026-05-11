"""
搜索理论在婚恋场景的可视化 — Streamlit 应用
"""

import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
import matplotlib.font_manager as fm
import numpy as np

from mdp import (
    Params,
    solve_reservation_curve,
    simulate_one_life,
    simulate_population,
    compute_population_stats,
    get_truncnorm,
)

st.set_page_config(
    page_title="搜索理论在婚恋场景的可视化",
    page_icon="💍",
    layout="wide",
)


def setup_chinese_font():
    fm.fontManager.__init__()
    candidate_fonts = [
        "Noto Sans CJK SC", "Noto Sans CJK JP",
        "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
        "PingFang SC", "Heiti SC",
        "Microsoft YaHei", "SimHei",
        "Arial Unicode MS", "DejaVu Sans",
    ]
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for font in candidate_fonts:
        if font in available_fonts:
            chosen = font
            break
    if chosen:
        matplotlib.rcParams["font.sans-serif"] = [chosen] + candidate_fonts
    else:
        matplotlib.rcParams["font.sans-serif"] = candidate_fonts
    matplotlib.rcParams["axes.unicode_minus"] = False


setup_chinese_font()

DEFAULTS = {
    "lam": 2.0, "rho": 0.05,
    "a_min": 22, "a_max": 45,
    "mu": 0.5, "sigma": 0.20, "n_sim": 1000,
}


@st.cache_data
def cached_solve(lam, rho, mu, sigma, a_min, a_max):
    params = Params(
        lam=lam, rho=rho, mu=mu, sigma=sigma,
        a_min=float(a_min), a_max=float(a_max), da=0.2,
    )
    solution = solve_reservation_curve(params)
    return params, solution


@st.cache_data
def cached_simulate_population(lam, rho, mu, sigma, a_min, a_max, n_sim, seed=42):
    params, solution = cached_solve(lam, rho, mu, sigma, a_min, a_max)
    sims = simulate_population(params, solution, n=n_sim, seed=seed)
    stats = compute_population_stats(sims)
    return sims, stats


st.title("搜索理论在婚恋场景的可视化")
st.markdown("**基于连续时间最优停止理论, 演示择偶决策的最优阈值随年龄的演化**")

st.markdown("""
在婚恋择偶中, 个体面临一个序贯决策问题: 每遇到一个潜在伴侣, 都要在"接受、终止搜索"
与"拒绝、继续等待"之间选择。这个决策没有第二次机会——拒绝意味着永远拒绝,
接受意味着搜索结束。

这个问题在数学上属于**最优停止问题 (Optimal Stopping Problem)**。其核心洞察是:
存在一个**保留质量 (reservation quality)**, 即一个随年龄变化的阈值——遇到的对象
超过该阈值就接受、低于则继续等待。

本项目以连续时间随机搜索模型为框架, 演示在不同参数下, 这个保留质量曲线如何变化,
以及它如何在群体层面上塑造结婚率、平均结婚年龄、配偶质量等可观察的统计量。

一些常见的恋爱叙事——例如"年纪大了就不挑了"、"选择越多反而越难定下来"——
都可以在这个模型里找到精确的对应。
""")

st.divider()

with st.sidebar:
    st.header("参数面板")
    st.caption("拖动滑块, 右侧实时更新均衡分析。")

    if st.button("恢复默认值"):
        for key, val in DEFAULTS.items():
            st.session_state[key] = val
        st.rerun()

    st.divider()

    st.subheader("基本参数")

    lam = st.slider(
        "每年遇到潜在伴侣的人数",
        0.5, 10.0,
        st.session_state.get("lam", DEFAULTS["lam"]),
        0.5, key="lam",
    )
    with st.expander("说明"):
        st.markdown("""
对应模型中的泊松到达速率 λ。

反映个体所处的"婚恋市场密度"——较低值对应小城市、社交圈窄等情形,
较高值对应大城市、活跃的社交圈等情形。

注意: 这里的"潜在伴侣"指的是**值得纳入考虑的人**, 不是所有遇到的人。
""")

    rho = st.slider(
        "等待的不耐烦程度",
        0.01, 0.30,
        st.session_state.get("rho", DEFAULTS["rho"]),
        0.01, key="rho",
    )
    with st.expander("说明"):
        st.markdown("""
对应模型中的连续折扣率 ρ (年化)。

反映个体对"现在结婚"与"将来结婚"的相对偏好——较高值代表强烈倾向尽早确定关系,
较低值代表愿意花更多时间挑选。

这个参数和"每年遇到的人数"共同决定保留质量的高度——前者推高、后者压低。
""")

    a_min = st.slider(
        "开始考虑结婚的年龄",
        18, 30,
        st.session_state.get("a_min", DEFAULTS["a_min"]),
        1, key="a_min",
    )
    with st.expander("说明"):
        st.markdown("""
模拟开始的年龄。在此之前, 假设个体不参与婚恋市场。
""")

    a_max = st.slider(
        "不再考虑结婚的年龄",
        35, 60,
        st.session_state.get("a_max", DEFAULTS["a_max"]),
        1, key="a_max",
    )
    with st.expander("说明"):
        st.markdown("""
模拟终止的年龄——超过这个年龄, 模型假设个体不再寻找伴侣, 视为单身到底。

这个边界并非真实的"无法结婚的年龄", 而是模型的有限边界。
在该年龄之前, 保留质量会随年龄递减。
""")

    if a_min >= a_max:
        st.error("⚠ 起始年龄必须小于终止年龄, 请调整。")
        st.stop()

    st.divider()

    with st.expander("⚙ Advanced 高级参数"):
        mu = st.slider(
            "平均对象质量",
            0.3, 0.7,
            st.session_state.get("mu", DEFAULTS["mu"]),
            0.05, key="mu",
        )
        st.caption("""
对象质量假设服从截断正态分布 N(μ, σ²) 在 [0, 1] 上。

调整 μ 可以观察相对位移效应——绝对均值会被保留质量自动抵消, 但相对调整有意义。
""")

        sigma = st.slider(
            "对象质量的差异程度",
            0.05, 0.40,
            st.session_state.get("sigma", DEFAULTS["sigma"]),
            0.05, key="sigma",
        )
        st.caption("""
对应分布参数 σ。

较小值代表"对象大都差不多"——市场同质化, 保留质量低、决策快;
较大值代表"对象之间差异大"——优质者罕见, 保留质量高、决策慢。
""")

        n_sim = st.slider(
            "模拟人数 (用于人口统计)",
            100, 5000,
            st.session_state.get("n_sim", DEFAULTS["n_sim"]),
            100, key="n_sim",
        )
        st.caption("人数越多, 统计越平滑、计算越慢。")


params, solution = cached_solve(lam, rho, mu, sigma, a_min, a_max)
sims, stats = cached_simulate_population(lam, rho, mu, sigma, a_min, a_max, n_sim)


st.subheader("关键统计指标")

col1, col2, col3, col4 = st.columns(4)
col1.metric("结婚率", f"{stats.marriage_rate * 100:.1f}%")
col2.metric(
    "平均结婚年龄",
    f"{stats.mean_marry_age:.1f}" if stats.marriage_rate > 0 else "—"
)
col3.metric(
    "中位结婚年龄",
    f"{stats.median_marry_age:.1f}" if stats.marriage_rate > 0 else "—"
)
col4.metric(
    "平均配偶质量",
    f"{stats.mean_spouse_quality:.3f}" if stats.marriage_rate > 0 else "—"
)

st.caption(f"以上指标基于当前参数下 {n_sim} 个模拟个体的统计结果。")

st.divider()


st.subheader("保留质量随年龄的变化")

def make_q_star_chart(params, solution):
    fig, ax = plt.subplots(figsize=(10, 5))
    ages = solution.ages
    q_star = solution.q_star

    ax.fill_between(ages, q_star, 1.0, alpha=0.15, color="green", label="接受区")
    ax.fill_between(ages, 0.0, q_star, alpha=0.15, color="red", label="拒绝区")

    ax.axhline(y=params.mu, color="gray", linewidth=0.7, linestyle=":",
               alpha=0.5, label=f"对象平均质量 μ = {params.mu:.2f}")

    ax.plot(ages, q_star, color="darkblue", linewidth=2.5, label="保留质量 q*(a)")

    key_ages = [
        params.a_min,
        params.a_min + (params.a_max - params.a_min) * 0.33,
        params.a_min + (params.a_max - params.a_min) * 0.66,
        params.a_max - 1
    ]
    for ka in key_ages:
        idx = int((ka - params.a_min) / params.da)
        idx = min(max(idx, 0), len(q_star) - 1)
        ax.scatter([ages[idx]], [q_star[idx]], color="darkblue", s=80, zorder=5)
        ax.annotate(f"{q_star[idx]:.2f}",
                    xy=(ages[idx], q_star[idx]),
                    xytext=(5, 5), textcoords="offset points",
                    fontsize=10, color="darkblue")

    ax.set_xlabel("年龄", fontsize=12)
    ax.set_ylabel("保留质量阈值", fontsize=12)
    ax.set_xlim(params.a_min, params.a_max)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)
    return fig


fig_q = make_q_star_chart(params, solution)
st.pyplot(fig_q, use_container_width=True)

st.markdown("""
这条曲线刻画了最优策略: 在年龄 a 时, 遇到的对象质量超过 q*(a) 即接受, 否则继续等待。

曲线**单调递减**——这是模型的一个稳健结论, 在大多数参数组合下都成立。其经济学含义是:

**年轻时, 个体的"剩余搜索时间"长, 故拒绝当下、继续观望的期权价值高, 表现为高保留质量 (挑剔)**。

**年龄增长后, 剩余时间缩短, 等待的期权价值递减, 保留质量随之下降, 表现为"将就"**。

注意: 这里的"将就"不是个体性格的转变, 是数学上必然的结论——是机会成本递减的体现。
""")

st.divider()


st.subheader("单个个体的求偶人生")

if "life_seed" not in st.session_state:
    st.session_state.life_seed = 7

col_left, col_right = st.columns([1, 4])
with col_left:
    if st.button("🎲 重新模拟"):
        st.session_state.life_seed = int(np.random.randint(0, 100000))

life = simulate_one_life(params, solution, seed=st.session_state.life_seed)


def make_life_chart(life, params, solution):
    fig, ax = plt.subplots(figsize=(10, 5))
    ages = solution.ages
    q_star = solution.q_star

    ax.plot(ages, q_star, color="black", linewidth=1.5, linestyle="--",
            alpha=0.6, label="保留质量阈值 q*(a)")

    if life.encounters:
        rejected_ages = [e['age'] for e in life.encounters if not e['accepted']]
        rejected_q = [e['quality'] for e in life.encounters if not e['accepted']]
        if rejected_ages:
            ax.scatter(rejected_ages, rejected_q, color="steelblue", s=60,
                       alpha=0.6, label="遇到、拒绝",
                       edgecolors="white", linewidth=1)

        accepted = [e for e in life.encounters if e['accepted']]
        if accepted:
            a_age = accepted[0]['age']
            a_q = accepted[0]['quality']
            ax.scatter([a_age], [a_q], color="crimson", s=300, marker="*",
                       label="结婚的对象",
                       edgecolors="white", linewidth=2, zorder=5)

    ax.set_xlabel("年龄", fontsize=12)
    ax.set_ylabel("对象质量", fontsize=12)
    ax.set_xlim(params.a_min, params.a_max)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.3)

    if life.married:
        ax.set_title(
            f"这个人 {life.marry_age:.1f} 岁结婚, 配偶质量 {life.spouse_quality:.2f}",
            fontsize=12, pad=10
        )
    else:
        ax.set_title("这个人在终止年龄前未遇到合适对象, 单身到底",
                     fontsize=12, pad=10)

    return fig


fig_life = make_life_chart(life, params, solution)
st.pyplot(fig_life, use_container_width=True)

st.markdown("""
这是一个具体个体的求偶轨迹示例。每个蓝色点表示一次"遇到——拒绝"的事件;
红星表示最终结婚的对象。

注意:

**遇到的对象数量在不同年龄段不均匀**——这是泊松过程的特性, 不是错误。

**接受的对象不一定是遇到过的最优**——因为决策时不知道未来, 只能依据当下质量与阈值比较。

**结婚后不再有蓝点**——一旦决策, 搜索终止。

点击上方"重新模拟"按钮, 可以生成另一段不同的人生轨迹, 直观感受随机性。
""")

st.divider()


st.subheader("群体的结婚年龄分布")

def make_population_chart(sims, stats, params):
    fig, ax = plt.subplots(figsize=(10, 5))

    married_ages = [s.marry_age for s in sims if s.married]

    if married_ages:
        bins = np.arange(params.a_min, params.a_max + 1, 1)
        ax.hist(married_ages, bins=bins, color="steelblue",
                edgecolor="white", linewidth=1.2, alpha=0.85, label="结婚年龄分布")

        ax.axvline(x=stats.mean_marry_age, color="darkred", linewidth=2,
                   linestyle="--", label=f"平均: {stats.mean_marry_age:.1f} 岁")

    single_rate = 1 - stats.marriage_rate
    if single_rate > 0.01:
        ax.text(0.98, 0.95,
                f"结婚率: {stats.marriage_rate * 100:.1f}%\n"
                f"单身率: {single_rate * 100:.1f}%",
                transform=ax.transAxes,
                fontsize=11, verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.9))
    else:
        ax.text(0.98, 0.95,
                f"结婚率: {stats.marriage_rate * 100:.1f}%",
                transform=ax.transAxes,
                fontsize=11, verticalalignment="top",
                horizontalalignment="right",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="wheat", alpha=0.9))

    ax.set_xlabel("结婚年龄", fontsize=12)
    ax.set_ylabel("人数", fontsize=12)
    ax.set_xlim(params.a_min, params.a_max)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    return fig


fig_pop = make_population_chart(sims, stats, params)
st.pyplot(fig_pop, use_container_width=True)

st.markdown(f"""
这是当前参数下 {n_sim} 个模拟个体的群体统计——结婚年龄并非均匀分布:

**早期峰值**——在保留质量较高时, 个体往往等到出现"达标对象"才结婚,
但实际抽样会让一部分人在年龄较早时就遇到达标者

**长尾**——一部分人长期遇不到达标者, 直到保留质量降到足够低, 才接受

**单身比例**——若结婚率 < 100%, 表明在终止年龄前没有遇到任何超过当时阈值的对象

改变左侧参数可观察分布形态如何变化——例如增加"每年遇到人数",
分布会向左平移并集中。
""")

st.divider()


with st.expander("📖 项目说明"):
    st.markdown("""
本项目以连续时间最优停止理论为基础, 在婚恋场景下演示该机制的均衡解。

模型的数学骨架最早由 Lippman 和 McCall (1976) 等人在劳动力市场搜索的语境下提出,
后来被推广到一系列有"何时停止搜索"性质的决策问题——除了求职、择偶之外,
还包括购房、创业资金募集、风险投资退出时机等。其抽象结构可以应用于任何
"机会按某个速率到达、每次必须立即决定接受或继续等待"的场景。

本项目展示的不仅是均衡的存在性, 更是该理论对现实现象的解释力。
例如"年纪越大越不挑"、"选择越多反而越难定下来"、"等到老才结婚"等常见叙事,
都可以在这个数学框架内得到精确刻画。
""")

with st.expander("📐 数学背景 (给想深挖的人)"):
    st.markdown(r"""
本项目实现的是连续时间、单代理的最优停止问题, 配合泊松到达过程与截断正态分布的对象质量。

**状态**: 年龄 $a \in [a_{\min}, a_{\max}]$

**决策**: 在每次到达时, 接受 (终止) 或拒绝 (继续)

**过程**:
- 潜在伴侣按速率 $\lambda$ 的泊松过程到达
- 每次到达, 抽取质量 $q \sim \text{TruncNorm}(\mu, \sigma^2)|_{[0, 1]}$

**奖励**:
- 接受质量 $q$ 的伴侣, 终身效用 $= q \cdot (a_{\max} - a)$
- 不接受, 继续等待, 折扣率 $\rho$

**求解**: 连续时间 Bellman 方程

$$
\rho \cdot V(a) - V'(a) = \lambda \cdot \mathbb{E}\big[\max(q \cdot (a_{\max} - a) - V(a),\, 0)\big]
$$

边界: $V(a_{\max}) = 0$

**保留质量**: 在年龄 $a$, 决策的临界质量满足

$$
q^*(a) \cdot (a_{\max} - a) = V(a)
$$

**数值方法**: 在年龄网格上离散化, 逆向欧拉法递推 $V(a)$

**关键性质**: 在弱条件下, $q^*(a)$ 单调递减 (年龄越大、剩余时间越少、等待的期权价值越低)
""")
    st.markdown("**当前参数下的关键值:**")
    dist = get_truncnorm(params)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("λ (年化到达率)", f"{params.lam:.2f}")
    col2.metric("ρ (年化折扣率)", f"{params.rho:.3f}")
    col3.metric("E[q] (平均对象质量)", f"{dist.mean():.3f}")
    col4.metric("搜索窗口长度", f"{params.a_max - params.a_min:.0f} 年")

with st.expander("⚠ 模型局限"):
    st.markdown("""
这个模型有意做了大量简化, 用最干净的数学结构呈现核心机制。它**不是恋爱建议工具**。

主要简化包括:

- 单方决策——现实中匹配是双向的 (被追求方也有保留质量)
- 对象一旦拒绝即"消失"——现实中可能复联
- 质量是一维标量——现实中是多维 (性格、价值观、外貌、经济基础等)
- 质量分布静态——现实中市场会因年龄变化 (20 岁的市场和 35 岁的市场不同)
- 无搜索成本之外的成本——现实中维持关系、约会都有成本
- 完全理性、风险中性——现实中存在情感、偏见、损失厌恶

放松这些假设可得到双向匹配模型 (Gale-Shapley、Burdett-Coles 等)、动态质量分布模型、
行为搜索模型等扩展方向, 都是搜索理论与匹配理论的活跃研究方向。

**核心提示**: 模型用于理解机制, 不用于预测具体个体的最优决策。
""")

with st.expander("📚 参考文献"):
    st.markdown("""
1. **Lippman, S. A., & McCall, J. J. (1976).** "The Economics of Job Search: A Survey." 
   *Economic Inquiry* 14(2): 155-189.

   (搜索理论的经典综述, 求职版本的开山之作)

2. **Burdett, K., & Coles, M. G. (1997).** "Marriage and Class." 
   *Quarterly Journal of Economics* 112(1): 141-168.

   (将搜索理论拓展到婚恋匹配的代表作)

3. **Stigler, G. J. (1961).** "The Economics of Information." 
   *Journal of Political Economy* 69(3): 213-225.

   (搜索理论思想的源头之一)

4. **Mortensen, D. T. (1986).** "Job Search and Labor Market Analysis." 
   In *Handbook of Labor Economics* Vol. 2.

   (搜索理论的标准参考, Mortensen 因相关研究于 2010 年获诺贝尔经济学奖)
""")

st.divider()


st.caption("""
**操作提示**: 拖动左侧任意滑块, 页面将实时更新均衡分析。可尝试以下参数组合:

- 把"每年遇到的人数"调到 0.5 → 观察曲线下移、单身率上升
- 把"等待的不耐烦程度"调到 0.20 → 观察曲线下移、平均结婚年龄提前
- 把对象质量分布的标准差调到 0.40 → 观察"高方差市场"中的曲线变化 (挑剔成本上升)
""")

st.markdown("""
---

*本项目为应用数学专业本科生的兴趣作品。模型为简化建模,
旨在演示搜索理论对现实场景的解释力, **不构成任何婚恋建议**。*
""")
