import numpy as np
import matplotlib.pyplot as plt

# 全局配置：固定随机种子+中文显示
np.random.seed(42)
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================================================
# 任务1：NumPy数组基础操作
# ==================================================
print("=" * 60)
print("任务1：NumPy数组基础操作")
print("=" * 60)

# -------------------- 1.1 创建不同维度的数组 --------------------
print("\n1.1 不同维度数组创建")
# 1维数组
arr_1d = np.arange(1, 13)
print(f"1维数组：{arr_1d}，形状：{arr_1d.shape}")

# 2维数组
arr_2d = arr_1d.reshape(3, 4)
print(f"\n2维数组（3行4列）：\n{arr_2d}")
print(f"2维数组形状：{arr_2d.shape}")

# 3维数组
arr_3d = arr_1d.reshape(2, 3, 2)
print(f"\n3维数组（2个3×2矩阵）：\n{arr_3d}")
print(f"3维数组形状：{arr_3d.shape}")

# -------------------- 1.2 索引与切片操作 --------------------
print("\n" + "-"*40)
print("1.2 索引与切片操作")
# 1维切片
print(f"1维数组 第3到第8个元素（步长2）：{arr_1d[2:8:2]}")

# 2维索引切片
print(f"2维数组 第2行第3列元素：{arr_2d[1, 2]}")
print(f"2维数组 第2行全部元素：{arr_2d[1, :]}")
print(f"2维数组 第3列全部元素：{arr_2d[:, 2]}")
print(f"2维数组 前2行后2列：\n{arr_2d[:2, -2:]}")

# 布尔索引
print(f"\n2维数组中大于6的元素：{arr_2d[arr_2d > 6]}")

# -------------------- 1.3 形状变换操作 --------------------
print("\n" + "-"*40)
print("1.3 形状变换操作")
# reshape 重塑
arr_reshape = arr_1d.reshape(2, 6)
print(f"reshape为(2,6)，形状：{arr_reshape.shape}")

# 展平数组
arr_flat = arr_2d.flatten()
print(f"flatten展平为1维，形状：{arr_flat.shape}")

# 转置
arr_T = arr_2d.T
print(f"2维数组转置后形状：{arr_T.shape}")
print(f"转置结果：\n{arr_T}")

# 增维
arr_expand = np.expand_dims(arr_1d, axis=0)
print(f"增加行维度后形状：{arr_expand.shape}")

# -------------------- 1.4 矩阵基本运算函数 --------------------
print("\n" + "-"*40)
print("1.4 矩阵基本运算函数实现")

def matrix_add(A, B):
    """矩阵加法"""
    return A + B

def matrix_element_mul(A, B):
    """逐元素乘法（哈达玛积）"""
    return A * B

def matrix_dot(A, B):
    """矩阵乘法（点积）"""
    return A @ B

def matrix_transpose(A):
    """矩阵转置"""
    return A.T

# 测试运算
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(f"矩阵A：\n{A}")
print(f"矩阵B：\n{B}")
print(f"\n矩阵加法 A+B：\n{matrix_add(A, B)}")
print(f"\n逐元素乘法 A*B：\n{matrix_element_mul(A, B)}")
print(f"\n矩阵乘法 A@B：\n{matrix_dot(A, B)}")
print(f"\n矩阵A转置：\n{matrix_transpose(A)}")

# -------------------- 1.5 随机数据统计分析 --------------------
print("\n" + "-"*40)
print("1.5 随机数据统计分析")
# 生成1000个正态分布随机数
rand_data = np.random.normal(loc=50, scale=10, size=1000)

# 计算统计指标
mean_val = np.mean(rand_data)
std_val = np.std(rand_data)
median_val = np.median(rand_data)
q25, q75 = np.percentile(rand_data, [25, 75])

print(f"均值：{mean_val:.2f}")
print(f"标准差：{std_val:.2f}")
print(f"中位数：{median_val:.2f}")
print(f"25分位数：{q25:.2f}，75分位数：{q75:.2f}")
print(f"最大值：{np.max(rand_data):.2f}，最小值：{np.min(rand_data):.2f}")


# ==================================================
# 任务2：金融数据分析实战
# ==================================================
print("\n" + "=" * 60)
print("任务2：金融数据分析实战")
print("=" * 60)

# -------------------- 2.1 生成模拟股票价格 --------------------
print("\n2.1 生成模拟股票价格（几何布朗运动）")
def generate_stock_price(S0=100, mu=0.08, sigma=0.2, days=252):
    """
    生成股票日度价格序列
    S0: 初始价格
    mu: 年化收益率
    sigma: 年化波动率
    days: 交易日数量
    """
    dt = 1 / 252
    daily_ret = np.random.normal(
        loc=(mu - 0.5 * sigma**2) * dt,
        scale=sigma * np.sqrt(dt),
        size=days
    )
    prices = S0 * np.cumprod(1 + daily_ret)
    return np.insert(prices, 0, S0)  # 插入初始价格

# 生成2只股票1年行情
stock_a = generate_stock_price(S0=100, mu=0.12, sigma=0.25)  # 成长股
stock_b = generate_stock_price(S0=80, mu=0.06, sigma=0.15)   # 价值股
days = len(stock_a)

print(f"股票A：初始价{stock_a[0]:.2f}，期末价{stock_a[-1]:.2f}，共{days}个交易日")
print(f"股票B：初始价{stock_b[0]:.2f}，期末价{stock_b[-1]:.2f}，共{days}个交易日")

# -------------------- 2.2 收益率与波动率计算 --------------------
print("\n" + "-"*40)
print("2.2 收益率与波动率计算")
# 对数收益率
log_ret_a = np.diff(np.log(stock_a))
log_ret_b = np.diff(np.log(stock_b))

# 年化指标
annual_ret_a = np.mean(log_ret_a) * 252
annual_vol_a = np.std(log_ret_a) * np.sqrt(252)
annual_ret_b = np.mean(log_ret_b) * 252
annual_vol_b = np.std(log_ret_b) * np.sqrt(252)

print(f"股票A 年化收益率：{annual_ret_a:.2%}，年化波动率：{annual_vol_a:.2%}")
print(f"股票B 年化收益率：{annual_ret_b:.2%}，年化波动率：{annual_vol_b:.2%}")

# -------------------- 2.3 移动平均线计算 --------------------
print("\n" + "-"*40)
print("2.3 移动平均线（MA）计算")

def calc_ma(prices, window):
    """计算移动平均线，前端填充NaN对齐长度"""
    kernel = np.ones(window) / window
    ma = np.convolve(prices, kernel, mode="valid")
    return np.pad(ma, (window-1, 0), constant_values=np.nan)

ma5_a = calc_ma(stock_a, 5)
ma20_a = calc_ma(stock_a, 20)
ma5_b = calc_ma(stock_b, 5)
ma20_b = calc_ma(stock_b, 20)

print(f"股票A 5日均线末尾5个值：{np.round(ma5_a[-5:], 2)}")
print(f"股票A 20日均线末尾5个值：{np.round(ma20_a[-5:], 2)}")

# -------------------- 2.4 投资组合风险分析 --------------------
print("\n" + "-"*40)
print("2.4 投资组合风险分析")
# 合并收益率矩阵（行=资产，列=交易日）
ret_matrix = np.vstack([log_ret_a, log_ret_b])
# 日度协方差矩阵 → 年化协方差矩阵
daily_cov = np.cov(ret_matrix)
annual_cov = daily_cov * 252

print("年化协方差矩阵：")
print(np.round(annual_cov, 6))

# 投资组合权重：A占60%，B占40%
weights = np.array([0.6, 0.4])
port_return = weights @ np.array([annual_ret_a, annual_ret_b])
port_variance = weights.T @ annual_cov @ weights
port_vol = np.sqrt(port_variance)

print(f"\n组合权重：股票A {weights[0]:.0%}，股票B {weights[1]:.0%}")
print(f"组合年化收益率：{port_return:.2%}")
print(f"组合年化波动率：{port_vol:.2%}")
print(f"组合风险低于单买股票A：{port_vol < annual_vol_a}")

# -------------------- 2.5 可视化展示 --------------------
print("\n正在生成可视化图表...")

# 图1：股价与移动平均线
plt.figure(figsize=(12, 6))
plt.subplot(2, 1, 1)
plt.plot(stock_a, label="股票A收盘价", alpha=0.7)
plt.plot(ma5_a, label="MA5", lw=1.5)
plt.plot(ma20_a, label="MA20", lw=1.5)
plt.title("股票A价格与移动平均线")
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(2, 1, 2)
plt.plot(stock_b, label="股票B收盘价", alpha=0.7, color="orange")
plt.plot(ma5_b, label="MA5", lw=1.5, color="green")
plt.plot(ma20_b, label="MA20", lw=1.5, color="red")
plt.title("股票B价格与移动平均线")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 图2：收益率分布
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(log_ret_a, bins=30, alpha=0.7, density=True, label="股票A")
plt.title("股票A对数收益率分布")
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)
plt.hist(log_ret_b, bins=30, alpha=0.7, density=True, color="orange", label="股票B")
plt.title("股票B对数收益率分布")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# 图3：累计收益率对比
cum_a = np.cumprod(1 + np.diff(stock_a)/stock_a[:-1]) - 1
cum_b = np.cumprod(1 + np.diff(stock_b)/stock_b[:-1]) - 1
plt.figure(figsize=(10, 5))
plt.plot(cum_a, label="股票A累计收益率")
plt.plot(cum_b, label="股票B累计收益率")
plt.title("两只股票累计收益率对比")
plt.xlabel("交易日")
plt.ylabel("累计收益率")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

print("\n分析完成！")