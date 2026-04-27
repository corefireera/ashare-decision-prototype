# @Version : 1.0
# @Author  : 刘顺东

import pandas as pd

# 读取数据
df = pd.read_excel("market_data.xlsx", sheet_name="market_data")

# 计算情绪分数
df["score"] = (
    df["limit_up"] * 0.4
    - df["limit_down"] * 0.3
    + df["high_board"] * 0.3
    + df["above3_board"] * 0.2
    - df["break_rate"] * 5
)

# 次日涨停
df["next_day_limit_up"] = df["limit_up"].shift(-1)

# 取最后一天
today = df.iloc[-1]

# 计算相似度
df["dist"] = (
        abs(df["limit_up"] - today["limit_up"])
        + abs(df["high_board"] - today["high_board"]) * 2
        + abs(df["above3_board"] - today["above3_board"]) * 2
        + abs(df["break_rate"] - today["break_rate"]) * 10
        + abs(df["red"] - today["red"]) / 100
)

# 找最相似5天
similar = df.sort_values("dist").iloc[1:6]

# 输出结果
print(similar[["date", "score", "limit_up", "high_board", "above3_board"]])
print("次日涨停均值:",similar["next_day_limit_up"].mean())
print(similar[["date", "next_day_limit_up"]])
print("最大值:", similar["next_day_limit_up"].max())
print("最小值:", similar["next_day_limit_up"].min())

# ===== 判断强弱 ====
avg_limit = similar["next_day_limit_up"].mean()

if avg_limit >= 80:
    level = "强"
    advice = "可积极参与(中仓)"
elif avg_limit >= 60:
    level = "中偏强"
    advice = "可以轻仓试错"
elif avg_limit >= 40:
    level = "中"
    advice = "观望为主"
else:
    level = "弱"
    advice = "尽量空仓"

print("\n=====结果判断=====")
print("当前市场判断: ", level)
print("次日涨停预期: ", round(avg_limit, 1))
print("操作建议：",advice)


# ==== 信心度 ====
std = similar["next_day_limit_up"].std()
if std < 10:
    confidence = "高"
elif std < 20:
    confidence = "中"
else:
    confidence = "低"
print("信心度: ", confidence)
