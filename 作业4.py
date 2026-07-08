import numpy as np
import timeit

# 固定随机种子，保证结果可复现
np.random.seed(42)

# ==================================================
# 练习1：矩阵运算与性能优化
# ==================================================

# ---------- 任务1.1 矩阵乘法性能对比 ----------
print("=" * 50)
print("任务1.1 矩阵乘法性能对比（10次循环总耗时）")
A = np.random.rand(1000, 2000)
B = np.random.rand(2000, 3000)

def test_dot():
    return np.dot(A, B)

def test_at():
    return A @ B

def test_matmul():
    return np.matmul(A, B)

t_dot = timeit.timeit(test_dot, number=10)
t_at = timeit.timeit(test_at, number=10)
t_matmul = timeit.timeit(test_matmul, number=10)

print(f"np.dot(A, B):    {t_dot:.3f} s")
print(f"A @ B 运算符:    {t_at:.3f} s")
print(f"np.matmul(A, B): {t_matmul:.3f} s")
print()

# ---------- 任务1.2 内存布局(C/F)速度对比 ----------
print("=" * 50)
print("任务1.2 内存布局 行/列求和性能对比（50次循环总耗时）")
arr_c = np.random.rand(1000, 1000)          # 默认C顺序（行优先）
arr_f = np.asfortranarray(arr_c)            # F顺序（列优先）

# 按行求和（axis=1）
t_c_row = timeit.timeit(lambda: arr_c.sum(axis=1), number=50)
t_f_row = timeit.timeit(lambda: arr_f.sum(axis=1), number=50)
# 按列求和（axis=0）
t_c_col = timeit.timeit(lambda: arr_c.sum(axis=0), number=50)
t_f_col = timeit.timeit(lambda: arr_f.sum(axis=0), number=50)

print(f"C顺序(行优先) 按行求和：{t_c_row*1000:.2f} ms")
print(f"F顺序(列优先) 按行求和：{t_f_row*1000:.2f} ms")
print(f"C顺序(行优先) 按列求和：{t_c_col*1000:.2f} ms")
print(f"F顺序(列优先) 按列求和：{t_f_col*1000:.2f} ms")
print()

# ---------- 任务1.3 避免临时内存分配 ----------
print("=" * 50)
print("任务1.3 out参数避免临时内存分配，计算 A² + 2A + 1")
A_opt = np.random.rand(2000, 2000)

# 普通写法：产生多个临时数组
res_normal = A_opt ** 2 + 2 * A_opt + 1

# 优化写法：预分配内存，用out参数无临时分配
res_opt = np.empty_like(A_opt)
temp_sq = np.empty_like(A_opt)
temp_2a = np.empty_like(A_opt)

np.multiply(A_opt, A_opt, out=temp_sq)
np.multiply(2, A_opt, out=temp_2a)
np.add(temp_sq, temp_2a, out=res_opt)
np.add(res_opt, 1, out=res_opt)

print(f"两种计算结果一致性验证：{np.allclose(res_normal, res_opt)}")
print()

# ==================================================
# 练习2：金融数据分析实战
# ==================================================

# ---------- 任务2.1 股票对数收益率 ----------
print("=" * 50)
print("任务2.1 每日对数收益率计算")
prices = np.array([100, 102, 105, 103, 107])
# 方法1：切片相除后取对数
returns1 = np.log(prices[1:] / prices[:-1])
# 方法2：先取对数再用diff差分
returns2 = np.diff(np.log(prices))

print(f"股价序列：{prices}")
print(f"对数收益率：{returns1.round(6)}")
print(f"两种实现等价验证：{np.allclose(returns1, returns2)}")
print()

# ---------- 任务2.2 移动平均线(MA) ----------
print("=" * 50)
print("任务2.2 5日、20日移动平均线计算")
# 生成100个交易日随机股价
price_100d = np.random.normal(loc=0, scale=2, size=100).cumsum() + 100

def moving_average(arr, window):
    """np.convolve实现移动平均"""
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")

ma5 = moving_average(price_100d, 5)
ma20 = moving_average(price_100d, 20)

print(f"原始股价长度：{len(price_100d)}")
print(f"5日移动平均线长度：{len(ma5)}，前5个值：{ma5[:5].round(2)}")
print(f"20日移动平均线长度：{len(ma20)}，前5个值：{ma20[:5].round(2)}")
print()

# ---------- 任务2.3 风险分析：波动率+相关系数 ----------
print("=" * 50)
print("任务2.3 多股票年化波动率与相关系数矩阵")
# 1000支股票，252个交易日的收益率
ret_matrix = np.random.normal(loc=0.0005, scale=0.02, size=(1000, 252))
trade_days = 252

# 年化波动率 = 日标准差 × √252，keepdims保持维度
daily_std = ret_matrix.std(axis=1, keepdims=True)
annual_vol = daily_std * np.sqrt(trade_days)

# 股票间相关系数矩阵
corr_matrix = np.corrcoef(ret_matrix)

print(f"前5支股票年化波动率：{annual_vol[:5].flatten().round(4)}")
print(f"相关系数矩阵形状：{corr_matrix.shape}")
print(f"前3支股票子相关矩阵：\n{corr_matrix[:3, :3].round(4)}")