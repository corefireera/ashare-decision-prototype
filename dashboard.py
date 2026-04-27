import streamlit as st
import pandas as pd



def generate_ai_summary(latest_market, decision, reason, similar_df):
    try:
        from openai import OpenAI
        import os

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("未配置 OPENAI_API_KEY")

        client = OpenAI(api_key=api_key)

        similar_text = "无"
        if not similar_df.empty:
            similar_text = similar_df.to_string(index=False)

        prompt = f"""
你是一个A股超短线交易员。

今日市场数据：
- 情绪：{latest_market['sentiment']}
- 最高板：{latest_market['high_board']}
- 炸板率：{latest_market['break_rate']}
- 三板数量：{latest_market['third_limit']}

历史相似日：
{similar_text}

当前系统判断：
- 决策：{decision}
- 原因：{reason}

请用交易员语言输出一段简短分析，包括：
1. 当前市场状态
2. 核心风险
3. 最终建议

要求：
- 像人说话
- 不要机械
- 控制在120字以内
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )

        return response.choices[0].message.content.strip()

    except Exception:
        sentiment = str(latest_market["sentiment"]).strip()
        high_board = int(latest_market["high_board"])
        break_rate = float(latest_market["break_rate"])
        third_limit = int(latest_market["third_limit"])

        text = f"当前市场情绪{sentiment}，最高板{high_board}板，炸板率{break_rate:.2%}。"

        if high_board >= 5 and third_limit <= 1:
            text += "高度仍在，但梯队偏弱，更像高位博弈。"
        elif sentiment == "强" and third_limit >= 2 and break_rate < 0.25:
            text += "情绪和梯队都有一定支撑，市场仍有延续机会。"
        elif sentiment == "弱":
            text += "整体偏弱，出手胜率一般。"
        else:
            text += "当前更偏震荡分歧，机会和风险并存。"

        if not similar_df.empty and "next_sentiment" in similar_df.columns:
            next_sentiments = similar_df["next_sentiment"].dropna().tolist()
            if next_sentiments.count("强") >= 2:
                text += "结合历史相似日，次日有继续强化概率。"
            elif next_sentiments.count("弱") >= 2:
                text += "结合历史相似日，次日转弱风险要注意。"

        text += f" 综合来看，建议：{decision}。"
        return text


def agent_decision(latest_market, similar_df):
    sentiment = str(latest_market["sentiment"]).strip()
    high_board = int(latest_market["high_board"])
    break_rate = float(latest_market["break_rate"])
    third_limit = int(latest_market["third_limit"])

    # === 第一层：基础判断 ===
    if high_board >= 5 and break_rate > 0.25:
        core_decision = "禁止交易"
        reason = "高位分歧，容易大面"
    
    elif sentiment == "强" and high_board >= 4 and third_limit >= 2 and break_rate < 0.25:
        core_decision = "可以交易"
        reason = "主升结构完整"
    
    elif sentiment in ["中", "强"] and high_board >= 3:
        core_decision = "轻仓试错"
        reason = "有机会但不稳定"
    
    else:
        core_decision = "观望"
        reason = "无明显机会"

    # === 第二层：结合历史修正 ===
    if not similar_df.empty:
        avg_limit_up = similar_df["next_limit_up"].dropna().mean()

        if pd.notna(avg_limit_up):
            if avg_limit_up < 20:
                core_decision = "观望"
                reason += " + 历史推演偏弱"
            elif avg_limit_up > 40 and core_decision != "禁止交易":
                reason += " + 历史强化"

    return core_decision, reason


def add_next_day_info(df: pd.DataFrame, similar_df: pd.DataFrame) -> pd.DataFrame:
    if similar_df.empty:
        return similar_df

    base_df = df.copy().sort_values("date").reset_index(drop=True)

    next_limit_up = []
    next_sentiment = []
    next_high_board = []

    for sim_date in similar_df["date"]:
        idx_list = base_df.index[base_df["date"] == sim_date].tolist()
        if not idx_list or idx_list[0] + 1 >= len(base_df):
            next_limit_up.append(None)
            next_sentiment.append(None)
            next_high_board.append(None)
            continue

        next_row = base_df.iloc[idx_list[0] + 1]
        next_limit_up.append(next_row.get("limit_up"))
        next_sentiment.append(next_row.get("sentiment"))
        next_high_board.append(next_row.get("high_board"))

    similar_df = similar_df.copy()
    similar_df["next_limit_up"] = next_limit_up
    similar_df["next_sentiment"] = next_sentiment
    similar_df["next_high_board"] = next_high_board
    return similar_df


FEATURE_COLS = [
    "red", "green", "limit_up", "limit_down", "break_rate",
    "first_limit", "second_limit", "third_limit",
    "above3_board", "high_board", "total_board"
]

WEIGHTS = {
    "red": 0.5,
    "green": 0.5,
    "limit_up": 1.0,
    "limit_down": 1.0,
    "break_rate": 3.0,
    "first_limit": 0.8,
    "second_limit": 1.5,
    "third_limit": 1.5,
    "above3_board": 2.0,
    "high_board": 3.0,
    "total_board": 2.0,
}




def find_similar_days(df: pd.DataFrame, target_date: str, top_n: int = 3) -> pd.DataFrame:
    work_df = df.copy()

    # 只保留需要字段完整的行
    work_df = work_df.dropna(subset=["date", "sentiment"] + FEATURE_COLS)

    # 转成数值，避免字符串干扰
    for col in FEATURE_COLS:
        work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

    work_df = work_df.dropna(subset=FEATURE_COLS)

    # 按日期排序
    work_df = work_df.sort_values("date")

    target_row = work_df[work_df["date"] == target_date]
    if target_row.empty:
        return pd.DataFrame()

    target_row = target_row.iloc[0]
    target_sentiment = target_row["sentiment"]

    # 优先找“同情绪”的历史数据
    history_df = work_df[
        (work_df["date"] < target_date) & (work_df["sentiment"] == target_sentiment)
    ].copy()

    # 如果同情绪历史为空，再退回到全历史查找
    if history_df.empty:
        history_df = work_df[work_df["date"] < target_date].copy()

    if history_df.empty:
        return pd.DataFrame()

    # 加权距离
    for col in FEATURE_COLS:
        history_df[f"{col}_diff2"] = ((history_df[col] - target_row[col]) ** 2) * WEIGHTS[col]

    diff_cols = [f"{col}_diff2" for col in FEATURE_COLS]
    history_df["distance"] = history_df[diff_cols].sum(axis=1)

    result = history_df.sort_values("distance").head(top_n).copy()
    result["distance"] = result["distance"].round(2)

    keep_cols = [
        "date", "sentiment", "high_board",
        "limit_up", "limit_down", "break_rate", "distance"
    ]
    keep_cols = [c for c in keep_cols if c in result.columns]
    return result[keep_cols]


st.set_page_config(page_title="超短线情绪系统", layout="wide")

st.title("A股超短线辅助决策系统 · Prototype")
st.caption("基于市场情绪、梯队结构与历史相似日匹配的个人研究型决策原型。")

excel_file = "market_data_clean_v1.xlsx"

market_df = pd.read_excel(excel_file, sheet_name="market_data")
stocks_df = pd.read_excel(excel_file, sheet_name="stocks_daily")

market_df["date"] = (
    market_df["date"]
    .astype(str)
    .str.replace(",", "")
    .str.replace(".0", "", regex=False)
    .str.strip()
)

stocks_df["date"] = (
    stocks_df["date"]
    .astype(str)
    .str.replace(",", "")
    .str.replace(".0", "", regex=False)
    .str.strip()
)

market_df = market_df.dropna(subset=["date"])
stocks_df = stocks_df.dropna(subset=["date"])

# 去掉空记录
market_df = market_df.dropna(subset=["red", "green"])

# 按日期排序，并去重
market_df = market_df.sort_values("date")
market_df = market_df.drop_duplicates(subset=["date"], keep="last")

latest_date = market_df["date"].iloc[-1]
latest_market = market_df.iloc[-1]
latest_stocks = stocks_df[stocks_df["date"] == latest_date]

# 统一提前定义，后面多个模块共用
sentiment = str(latest_market["sentiment"]).strip()
high_board = int(latest_market["high_board"])
break_rate = float(latest_market["break_rate"])
third_limit = int(latest_market["third_limit"])
second_limit = int(latest_market["second_limit"])
above3_board = int(latest_market["above3_board"])
main_theme = str(latest_market.get("main_theme", "")).strip()

st.subheader(f"最新交易日：{latest_date}")


st.subheader("交易环境判断")

trade_permission = "观察"
trade_reason = "市场处于过渡阶段"

# 关键字段
third_limit = int(latest_market["third_limit"])
second_limit = int(latest_market["second_limit"])
above3_board = int(latest_market["above3_board"])
total_board = int(latest_market["total_board"])

# 1. 禁止交易：高位分歧、弱势、炸板过高
if (high_board >= 5 and break_rate > 0.25) or sentiment == "弱":
    trade_permission = "禁止交易"
    trade_reason = "高位分歧或情绪偏弱，容易大面"

# 2. 可以交易：主升结构完整
elif sentiment == "强" and high_board >= 4 and third_limit >= 2 and break_rate < 0.25:
    trade_permission = "可以交易"
    trade_reason = "主升结构，龙头与梯队共振"

# 3. 轻仓试错：有强度但结构不完整
elif sentiment in ["中", "强"] and high_board >= 3 and break_rate < 0.35:
    trade_permission = "轻仓试错"
    trade_reason = "有一定机会，但结构不够完整"

# 显示结果
if trade_permission == "禁止交易":
    st.error(f"❌ {trade_permission}：{trade_reason}")
elif trade_permission == "可以交易":
    st.success(f"✅ {trade_permission}：{trade_reason}")
else:
    st.warning(f"⚠️ {trade_permission}：{trade_reason}")



st.subheader("交易评分系统")

score = 0
score_reason = []

# 1. 情绪评分
if sentiment == "强":
    score += 25
    score_reason.append("情绪强 +25")
elif sentiment == "中":
    score += 15
    score_reason.append("情绪中 +15")
else:
    score += 5
    score_reason.append("情绪弱 +5")

# 2. 高度评分
if high_board >= 4:
    score += 20
    score_reason.append("高度充足 +20")
elif high_board == 3:
    score += 12
    score_reason.append("有一定高度 +12")
else:
    score += 5
    score_reason.append("高度不足 +5")

# 3. 梯队评分
if third_limit >= 2:
    score += 20
    score_reason.append("三板梯队完整 +20")
elif second_limit >= 4:
    score += 15
    score_reason.append("二板梯队尚可 +15")
else:
    score += 5
    score_reason.append("梯队偏弱 +5")

# 4. 炸板率评分
if break_rate < 0.20:
    score += 20
    score_reason.append("炸板率低 +20")
elif break_rate < 0.30:
    score += 12
    score_reason.append("炸板率中等 +12")
else:
    score += 3
    score_reason.append("炸板率偏高 +3")

# 5. 高位风险修正
if high_board >= 5 and third_limit <= 1:
    score -= 15
    score_reason.append("高位孤龙 -15")

if high_board >= 5 and break_rate > 0.25:
    score -= 20
    score_reason.append("高位分歧 -20")

# 限制在 0~100
score = max(0, min(score, 100))

# 显示评分
st.metric("今日交易评分", f"{score}/100")

# 评分结论
if score >= 80:
    st.success("评分结论：可交易，优先龙头与前排核心")
elif score >= 60:
    st.warning("评分结论：可轻仓试错，必须严格筛选")
else:
    st.error("评分结论：不适合交易，以观察为主")

# 展示评分明细
with st.expander("查看评分明细"):
    for item in score_reason:
        st.write("-", item)


st.subheader("盘前行为建议")

if trade_permission == "禁止交易":
    st.markdown("""
- 不接高位
- 不低吸高位龙头
- 不做情绪票
- 只观察，不开新仓
""")

elif trade_permission == "可以交易":
    st.markdown("""
- 只做龙头或前排核心
- 优先做有梯队支撑的方向
- 不做后排杂毛
- 不追已经大幅高开的票
""")

else:
    st.markdown("""
- 只小仓试错
- 只做最强一个方向
- 不追高
- 盘中不及预期立刻撤
""")
    

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("红盘", int(latest_market["red"]))
c2.metric("绿盘", int(latest_market["green"]))
c3.metric("涨停", int(latest_market["limit_up"]))
c4.metric("跌停", int(latest_market["limit_down"]))
c5.metric("炸板率", f'{latest_market["break_rate"]:.2%}')
c6.metric("最高板", int(latest_market["high_board"]))


st.subheader("情绪与梯队")
d1, d2, d3, d4, d5 = st.columns(5)
d1.metric("首板", int(latest_market["first_limit"]))
d2.metric("二板", int(latest_market["second_limit"]))
d3.metric("三板", int(latest_market["third_limit"]))
d4.metric("4板及以上", int(latest_market["above3_board"]))
d5.metric("连板总数", int(latest_market["total_board"]))

st.markdown(f"**市场情绪：** {latest_market['sentiment']}")

if pd.notna(latest_market.get("leader_stock", None)):
    st.markdown(f"**龙头股：** {latest_market['leader_stock']}")
if pd.notna(latest_market.get("leader_type", None)):
    st.markdown(f"**龙头类型：** {latest_market['leader_type']}")
if pd.notna(latest_market.get("leader_note", None)):
    st.markdown(f"**龙头备注：** {latest_market['leader_note']}")

if "market_note" in market_df.columns and pd.notna(latest_market.get("market_note", None)):
    st.markdown(f"**市场备注：** {latest_market['market_note']}")
if "main_theme" in market_df.columns and pd.notna(latest_market.get("main_theme", None)):
    st.markdown(f"**主线题材：** {latest_market['main_theme']}")
if "operation_advice" in market_df.columns and pd.notna(latest_market.get("operation_advice", None)):
    st.markdown(f"**操作建议：** {latest_market['operation_advice']}")

# 新增：明日预判
st.subheader("明日预判")

if high_board >= 5 and break_rate > 0.25 and third_limit <= 2:
    st.error("明日预判：高位分歧加大，不宜接力高位龙头，优先防守。")

elif sentiment == "强" and break_rate < 0.20 and third_limit >= 2 and above3_board >= 2:
    st.success("明日预判：主升延续概率较大，可优先关注龙头与前排核心。")

elif sentiment == "强" and high_board >= 5 and third_limit <= 1:
    st.warning("明日预判：高度仍在，但梯队偏弱，更像高位博弈，谨慎追高。")

elif sentiment == "弱" and high_board <= 3:
    st.warning("明日预判：情绪偏弱，建议控制仓位，以观察为主。")

elif break_rate > 0.35:
    st.warning("明日预判：分歧较大，明天更适合等确认，不宜激进。")

else:
    st.info("明日预判：市场处于过渡阶段，可小仓试错，重点看竞价与承接。")


st.subheader("双冰点识别")

recent_df = market_df.sort_values("date").tail(2).copy()

double_ice_signal = False
ice_reason = []

if len(recent_df) == 2:
    recent_df["down_ratio"] = recent_df["green"] / (recent_df["red"] + recent_df["green"])

    day1 = recent_df.iloc[0]
    day2 = recent_df.iloc[1]

    cond_down = day1["down_ratio"] >= 0.80 and day2["down_ratio"] >= 0.80
    cond_high = day1["high_board"] <= 3 and day2["high_board"] <= 3
    cond_ladder = (
        day1["third_limit"] <= 1 and day1["above3_board"] <= 1 and
        day2["third_limit"] <= 1 and day2["above3_board"] <= 1
    )

    cond_zt = (
        "zt_index" in recent_df.columns and
        pd.notna(day1["zt_index"]) and pd.notna(day2["zt_index"]) and
        day1["zt_index"] <= -1 and day2["zt_index"] <= -1
    )

    cond_lb = (
        "lb_index" in recent_df.columns and
        pd.notna(day1["lb_index"]) and pd.notna(day2["lb_index"]) and
        day1["lb_index"] <= -1 and day2["lb_index"] <= -1
    )

    if cond_down and cond_high and cond_ladder and cond_zt and cond_lb:
        double_ice_signal = True
        ice_reason.append("连续两天市场普跌，且高度压缩")
        ice_reason.append("昨日涨停表现、昨日连板表现连续为负")


    # 计算两天下跌占比
    recent_df["down_ratio"] = recent_df["green"] / (recent_df["red"] + recent_df["green"])

    day1 = recent_df.iloc[0]
    day2 = recent_df.iloc[1]

    cond_down_1 = day1["down_ratio"] >= 0.80
    cond_down_2 = day2["down_ratio"] >= 0.80

    cond_high_1 = day1["high_board"] <= 3
    cond_high_2 = day2["high_board"] <= 3

    cond_ladder_1 = day1["third_limit"] <= 1 and day1["above3_board"] <= 1
    cond_ladder_2 = day2["third_limit"] <= 1 and day2["above3_board"] <= 1

    # 双冰点：连续两天极弱 + 高度压缩
    if cond_down_1 and cond_down_2 and cond_high_1 and cond_high_2:
        double_ice_signal = True
        ice_reason.append("连续两天下跌家数占比高，且最高板压缩")

    # 补充：如果梯队也连续很弱，进一步加强信号
    if cond_ladder_1 and cond_ladder_2:
        ice_reason.append("连续两天连板梯队较弱")

if double_ice_signal:
    st.success("✅ 双冰点信号：次日容易出现情绪修复或转折机会")
    for r in ice_reason:
        st.write("-", r)
    st.info("行为建议：优先看低位转强、情绪修复，不追高，不做后排。")
else:
    st.info("暂无明显双冰点信号")


st.subheader("弱分歧识别（高风险区）")

down_ratio_today = latest_market["green"] / (latest_market["red"] + latest_market["green"])

if (
    sentiment == "弱"
    and down_ratio_today >= 0.65
    and high_board >= 4
):
    st.warning("⚠️ 弱分歧阶段：不是冰点，也不是主升 → 最容易亏钱，建议空仓")
else:
    st.info("未进入明显弱分歧危险区")


st.subheader("样例观察标的")
st.caption("仅用于展示系统字段结构，不构成个股推荐。")
st.dataframe(latest_stocks, use_container_width=True)

st.subheader("最近20日市场数据")

with st.expander("查看最近20日市场数据"):
    st.dataframe(recent_df, use_container_width=True)

st.subheader("策略判断")

if high_board <= 2 and sentiment == "弱":
    st.error("冰点阶段 → 只观察，谨慎出手")

elif break_rate > 0.40:
    st.warning("分歧阶段 → 炸板率过高，注意风险")

elif high_board >= 4 and sentiment == "强" and break_rate < 0.25 and third_limit >= 2:
    st.success("主升阶段 → 可积极参与龙头")

elif high_board >= 4 and sentiment == "强":
    st.warning("高度虽在，但梯队偏弱 → 更像高位博弈，不宜激进")

elif sentiment == "弱":
    st.error("情绪弱 → 控仓 / 不出手")

elif sentiment == "中":
    if break_rate > 0.35:
        st.warning("情绪中 + 炸板高 → 风险大，谨慎")
    else:
        st.warning("情绪中 → 只做最强龙头")

elif sentiment == "强":
    st.success("情绪强 → 可参与核心股")

else:
    st.info("暂无明确信号 → 继续观察")

st.subheader("风险识别（禁止场景）")

weak_theme = main_theme in ["", "nan", "None", "杂毛", "跟风"]

if high_board >= 5 and break_rate > 0.25:
    st.error("❌ 高位龙头出现分歧 → 禁止接力 / 禁止低吸（高位大面结构）")

elif high_board >= 5 and break_rate > 0.30:
    st.warning("⚠️ 高位分歧 → 龙头进入博弈阶段，风险大")

elif high_board <= 2 and sentiment == "弱":
    st.error("❌ 冰点阶段 → 禁止出手")

else:
    st.success("当前无明显禁止交易结构")




st.subheader("历史最相似日")

similar_df = find_similar_days(market_df, latest_date, top_n=3)
similar_df = add_next_day_info(market_df, similar_df)

if similar_df.empty:
    st.info("暂无足够历史数据用于相似日匹配")
else:
    st.dataframe(similar_df, use_container_width=True)

if not similar_df.empty:
    st.subheader("次日预期推演")

    avg_limit_up = similar_df["next_limit_up"].dropna().mean()
    sentiments = similar_df["next_sentiment"].dropna().tolist()

    if pd.notna(avg_limit_up):
        st.write(f"历史相似日次日平均涨停数：{avg_limit_up:.1f}")

    if sentiments:
        if sentiments.count("强") >= 2:
            st.success("历史推演：次日大概率继续强化")
        elif sentiments.count("弱") >= 2:
            st.error("历史推演：次日容易转弱")
        else:
            st.warning("历史推演：分歧震荡概率大")

st.subheader("交易结论（核心判断）")

if high_board >= 5 and break_rate > 0.25:
    st.error("🚫 禁止交易：高位分歧 → 极易吃大面")

elif (
    high_board >= 4
    and sentiment == "强"
    and break_rate < 0.25
    and third_limit >= 2
):
    st.success("✅ 可以出手：主升结构 → 龙头+梯队共振")

elif high_board >= 4 and sentiment == "强":
    st.warning("⚠️ 谨慎：只有高度，没有足够梯队支撑 → 容易炸")

elif sentiment == "弱":
    st.error("🚫 禁止交易：情绪弱 → 胜率低")

elif break_rate > 0.35:
    st.warning("⚠️ 谨慎：分歧大 → 容易炸板")

else:
    st.info("⚪ 观望：没有明显机会")



st.subheader("🧠 Agent最终决策")

decision, reason = agent_decision(latest_market, similar_df)

if decision == "禁止交易":
    st.error(f"🚫 {decision}：{reason}")
elif decision == "可以交易":
    st.success(f"✅ {decision}：{reason}")
elif decision == "轻仓试错":
    st.warning(f"⚠️ {decision}：{reason}")
else:
    st.info(f"⚪ {decision}：{reason}")


st.subheader("🧠 Agent分析（AI）")

ai_text = generate_ai_summary(latest_market, decision, reason, similar_df)

st.info(ai_text)


confidence = 70  # 可以根据评分 or 相似日波动算

st.metric("决策置信度", f"{confidence}%")

st.divider()
st.caption("免责声明：本系统仅用于个人研究、作品集展示与产品原型说明，不构成任何投资建议。页面中的个股、板块和历史数据仅用于展示系统结构与交互逻辑。")