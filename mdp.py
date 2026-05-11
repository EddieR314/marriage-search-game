"""
几岁应该结婚 — 连续时间最优停止模型核心算法

数学模型:
- 时间连续, 个体在 [a_min, a_max] 区间内寻找伴侣
- 潜在对象按速率 lambda 的泊松过程到达
- 每个对象的"质量" q ~ N(mu, sigma^2) 截断到 [0, 1]
- 决策者每见到一个对象, 立即决定结婚 or 拒绝
- 结婚: 终身效用 = q · (a_max - a) (剩余年限内享受)
- 拒绝: 继续等待, 折扣率 rho

求解目标: 保留质量曲线 q*(a)
- 含义: 在年龄 a 时, 遇到的对象 q >= q*(a) 就结婚, 否则拒绝
- 形式: 通常随年龄递减 (越老越将就)

求解方法: 连续时间 Bellman 方程的逆向数值求解
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict
from scipy import integrate
from scipy.stats import truncnorm


# ============================================================
# 数据结构
# ============================================================

@dataclass
class Params:
    """模型参数"""
    lam: float = 2.0          # 泊松到达速率 (每年遇到几个对象)
    rho: float = 0.05         # 连续折扣率 (年化)
    mu: float = 0.5           # 对象质量分布的均值 (在截断前)
    sigma: float = 0.2        # 对象质量分布的标准差
    a_min: float = 18.0       # 起始年龄
    a_max: float = 50.0       # 终止年龄
    da: float = 0.1           # 年龄离散步长 (用于数值求解)


@dataclass
class Solution:
    """求解结果"""
    ages: np.ndarray              # 年龄网格
    V: np.ndarray                 # 价值函数 V(a)
    q_star: np.ndarray            # 保留质量曲线 q*(a)


@dataclass
class LifeTrajectory:
    """单个个体的求偶人生轨迹"""
    married: bool                 # 是否结婚
    marry_age: Optional[float]    # 结婚年龄 (单身则为 None)
    spouse_quality: Optional[float]  # 配偶质量
    encounters: List[Dict]        # 所有遇到的对象 (年龄 + 质量 + 是否接受)


@dataclass
class PopulationStats:
    """人口统计"""
    marriage_rate: float          # 结婚率
    mean_marry_age: float         # 平均结婚年龄 (条件: 已婚)
    median_marry_age: float       # 中位结婚年龄
    mean_spouse_quality: float    # 平均配偶质量
    age_distribution: Dict[int, int]  # 各整数年龄结婚人数


# ============================================================
# 辅助函数: 截断正态分布
# ============================================================

def get_truncnorm(params: Params):
    """获取截断正态分布对象 (在 [0,1] 上)"""
    a, b = (0 - params.mu) / params.sigma, (1 - params.mu) / params.sigma
    return truncnorm(a, b, loc=params.mu, scale=params.sigma)


def quality_pdf(q: float, params: Params) -> float:
    """对象质量的概率密度函数"""
    dist = get_truncnorm(params)
    return dist.pdf(q)


def quality_cdf(q: float, params: Params) -> float:
    """对象质量的累积分布函数"""
    dist = get_truncnorm(params)
    return dist.cdf(q)


def expected_max_above_threshold(threshold: float, params: Params) -> float:
    """
    计算 E[max(q · S - V_threshold, 0)] 中的关键积分:
    给定阈值 q_t, 计算 E[(q - q_t) · I(q >= q_t)]
    
    即: 对所有"会被接受"的对象, 计算其超过阈值部分的期望值
    """
    if threshold >= 1.0:
        return 0.0
    if threshold <= 0.0:
        # 全部接受, 返回均值
        dist = get_truncnorm(params)
        return dist.mean() - threshold
    
    dist = get_truncnorm(params)
    
    # E[(q - threshold) · I(q >= threshold)]
    # = ∫_{threshold}^{1} (q - threshold) · f(q) dq
    
    def integrand(q):
        return (q - threshold) * dist.pdf(q)
    
    result, _ = integrate.quad(integrand, threshold, 1.0)
    return result


def acceptance_probability(threshold: float, params: Params) -> float:
    """对象被接受的概率: P(q >= threshold)"""
    if threshold >= 1.0:
        return 0.0
    if threshold <= 0.0:
        return 1.0
    return 1.0 - quality_cdf(threshold, params)


# ============================================================
# 核心: Bellman 方程逆向求解
# ============================================================

def remaining_value(a: float, q: float, params: Params) -> float:
    """
    若年龄 a 时与质量 q 的对象结婚, 终身效用的现值
    
    简化模型: 一次性获得 q · (a_max - a)
    (剩余年限内每年享受 q, 但简化为终值)
    """
    return q * (params.a_max - a)


def solve_reservation_curve(params: Params) -> Solution:
    """
    逆向求解保留价值曲线
    
    连续时间 Bellman:
        rho · V(a) - V'(a) = lam · E[max(remaining(a, q) - V(a), 0)]
    
    边界条件: V(a_max) = 0
    
    数值方法: 离散化年龄网格, 逆向欧拉法
        V(a - da) = V(a) - da · [lam · E[max(...)] - rho · V(a)]
    """
    ages = np.arange(params.a_min, params.a_max + params.da, params.da)
    n = len(ages)
    V = np.zeros(n)
    q_star = np.zeros(n)
    
    # 边界: 终止年龄, V = 0
    V[-1] = 0.0
    q_star[-1] = 1.0  # 形式上设为最高 (永远不结婚)
    
    # 逆向递推
    for i in range(n - 2, -1, -1):
        a = ages[i]
        a_next = ages[i + 1]
        V_next = V[i + 1]
        
        # 在 a_next 时, 保留质量 q*(a_next) 满足:
        # q*(a_next) · (a_max - a_next) = V(a_next)
        # 即: 接受质量 q 的人, 终身效用 q · (a_max - a_next), 必须 >= V(a_next)
        # 求解: q_star = V_next / (a_max - a_next)
        
        time_left = params.a_max - a_next
        if time_left > 0:
            q_thresh_next = V_next / time_left
        else:
            q_thresh_next = 1.0
        
        q_thresh_next = max(0.0, min(1.0, q_thresh_next))
        q_star[i + 1] = q_thresh_next
        
        # E[max(q · time_left - V_next, 0)]
        # = time_left · E[max(q - q_thresh_next, 0)]
        # = time_left · expected_max_above_threshold(q_thresh_next, params)
        expected_gain = time_left * expected_max_above_threshold(q_thresh_next, params)
        
        # Bellman 方程: rho · V(a) = lam · E[gain] + V'(a)
        # 即: V'(a) = rho · V(a) - lam · E[gain]
        # 逆向欧拉: V(a) ≈ V(a + da) - da · V'(a + da)
        # 即:      V[i] = V[i+1] - da · V'(a_next)
        V_prime_next = params.rho * V_next - params.lam * expected_gain
        V[i] = V_next - params.da * V_prime_next
        V[i] = max(V[i], 0.0)  # 价值函数非负
    
    # 处理 q_star[0]
    time_left_first = params.a_max - ages[0]
    if time_left_first > 0:
        q_star[0] = max(0.0, min(1.0, V[0] / time_left_first))
    else:
        q_star[0] = 1.0
    
    return Solution(ages=ages, V=V, q_star=q_star)


# ============================================================
# 模拟: 单个个体的求偶人生
# ============================================================

def simulate_one_life(params: Params, solution: Solution, 
                      seed: Optional[int] = None) -> LifeTrajectory:
    """
    模拟单个个体的求偶人生
    
    步骤:
    1. 从 a_min 开始, 按泊松过程生成对象到达时间
    2. 每次到达时, 抽取对象质量 q
    3. 检查 q >= q*(a) ? 是则结婚, 否则继续
    4. 直到结婚或到达 a_max
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()
    
    a = params.a_min
    encounters = []
    dist = get_truncnorm(params)
    
    while a < params.a_max:
        # 下一次对象到达的等待时间 (指数分布)
        wait_time = rng.exponential(1.0 / params.lam)
        a += wait_time
        
        if a >= params.a_max:
            break
        
        # 抽取对象质量
        q = float(dist.rvs(random_state=rng))
        
        # 找到当前年龄对应的保留质量
        idx = int((a - params.a_min) / params.da)
        idx = min(idx, len(solution.q_star) - 1)
        q_thresh = solution.q_star[idx]
        
        # 决策
        accepted = q >= q_thresh
        encounters.append({
            'age': a,
            'quality': q,
            'threshold': q_thresh,
            'accepted': accepted,
        })
        
        if accepted:
            return LifeTrajectory(
                married=True,
                marry_age=a,
                spouse_quality=q,
                encounters=encounters,
            )
    
    # 单身到底
    return LifeTrajectory(
        married=False,
        marry_age=None,
        spouse_quality=None,
        encounters=encounters,
    )


def simulate_population(params: Params, solution: Solution, 
                        n: int = 10000, 
                        seed: Optional[int] = None) -> List[LifeTrajectory]:
    """模拟 n 个个体"""
    if seed is not None:
        rng_master = np.random.default_rng(seed)
        seeds = rng_master.integers(0, 2**32, size=n)
    else:
        seeds = [None] * n
    
    return [simulate_one_life(params, solution, seed=int(s) if s is not None else None) 
            for s in seeds]


# ============================================================
# 统计
# ============================================================

def compute_population_stats(simulations: List[LifeTrajectory]) -> PopulationStats:
    """从一批模拟结果计算人口统计"""
    n = len(simulations)
    married = [s for s in simulations if s.married]
    n_married = len(married)
    
    marriage_rate = n_married / n if n > 0 else 0.0
    
    if n_married == 0:
        return PopulationStats(
            marriage_rate=0.0,
            mean_marry_age=0.0,
            median_marry_age=0.0,
            mean_spouse_quality=0.0,
            age_distribution={},
        )
    
    marry_ages = np.array([s.marry_age for s in married])
    qualities = np.array([s.spouse_quality for s in married])
    
    age_dist = {}
    for s in married:
        age_int = int(s.marry_age)
        age_dist[age_int] = age_dist.get(age_int, 0) + 1
    
    return PopulationStats(
        marriage_rate=marriage_rate,
        mean_marry_age=float(np.mean(marry_ages)),
        median_marry_age=float(np.median(marry_ages)),
        mean_spouse_quality=float(np.mean(qualities)),
        age_distribution=age_dist,
    )


# ============================================================
# 直接运行此文件可以快速测试
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("几岁应该结婚 - 连续时间最优停止模型")
    print("=" * 60)
    
    params = Params(
        lam=2.0,
        rho=0.05,
        mu=0.5,
        sigma=0.2,
        a_min=18.0,
        a_max=50.0,
        da=0.5,
    )
    
    print(f"\n参数: {params}")
    print("\n求解保留价值曲线...")
    solution = solve_reservation_curve(params)
    
    print(f"\n年龄网格: {solution.ages[0]:.1f} ~ {solution.ages[-1]:.1f}, 共 {len(solution.ages)} 点")
    print(f"\n几个关键点的保留质量:")
    for age in [20, 25, 30, 35, 40, 45]:
        idx = int((age - params.a_min) / params.da)
        if idx < len(solution.q_star):
            print(f"  {age} 岁: q* = {solution.q_star[idx]:.3f}")
    
    print(f"\n模拟 1000 个个体...")
    sims = simulate_population(params, solution, n=1000, seed=42)
    stats = compute_population_stats(sims)
    
    print(f"\n人口统计:")
    print(f"  结婚率: {stats.marriage_rate * 100:.1f}%")
    print(f"  平均结婚年龄: {stats.mean_marry_age:.1f}")
    print(f"  中位结婚年龄: {stats.median_marry_age:.1f}")
    print(f"  平均配偶质量: {stats.mean_spouse_quality:.3f}")
