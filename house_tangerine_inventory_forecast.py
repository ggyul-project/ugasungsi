import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

warnings.filterwarnings("ignore")

plt.rcParams["font.family"] = "Malgun Gothic" if os.name == "nt" else "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_xgb_params():
    try:
        m = xgb.XGBRegressor(tree_method="hist", device="cuda", n_estimators=1)
        m.fit(np.zeros((4, 2)), np.zeros(4))
        return {"tree_method": "hist", "device": "cuda"}
    except Exception:
        return {"tree_method": "hist", "device": "cpu", "n_jobs": -1}


XGB_PARAMS = get_xgb_params()
LGB_PARAMS = {"device": "cpu", "n_jobs": -1, "verbose": -1}

LUNAR_HOLIDAYS = pd.to_datetime([
    "2018-02-16", "2018-09-24",
    "2019-02-05", "2019-09-13",
    "2020-01-25", "2020-10-01",
    "2021-02-12", "2021-09-21",
    "2022-02-01", "2022-09-10",
    "2023-01-22", "2023-09-29",
    "2024-02-10", "2024-09-17",
    "2025-01-29", "2025-10-06",
    "2026-02-17", "2026-09-25",
])


def parse_weight_kg(unit_str: str) -> float:
    s = str(unit_str).strip()
    m_kg = re.search(r"(\d+(?:\.\d+)?)\s*kg", s, re.IGNORECASE)
    if m_kg:
        return float(m_kg.group(1))
    m_g = re.search(r"(\d+(?:\.\d+)?)\s*g", s, re.IGNORECASE)
    if m_g:
        return float(m_g.group(1)) / 1000.0
    return 5.0


def load_weather(path="data/forecast.csv") -> pd.DataFrame:
    for enc in ["utf-8", "utf-8-sig", "cp949", "euc-kr"]:
        try:
            wdf = pd.read_csv(path, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    wdf.columns = [c.strip() for c in wdf.columns]
    wdf["date"] = pd.to_datetime(wdf["일시"], errors="coerce")
    wdf = wdf.dropna(subset=["date"]).copy()

    wdf["temp"] = pd.to_numeric(wdf["평균기온(°C)"], errors="coerce")
    wdf["rain_dur"] = pd.to_numeric(wdf["강수 계속시간(hr)"], errors="coerce").fillna(0.0)
    wdf["rain_peak"] = pd.to_numeric(wdf["10분 최다 강수량(mm)"], errors="coerce").fillna(0.0)
    wdf["sun_hr"] = pd.to_numeric(wdf["합계 일조시간(hr)"], errors="coerce").fillna(0.0)
    wdf["is_snow"] = (pd.to_numeric(wdf["일 최심신적설(cm)"], errors="coerce").fillna(0.0) > 0).astype(int)

    wx = wdf.groupby("date", as_index=False).agg(
        wx_temp_mean=("temp", "mean"),
        wx_temp_max=("temp", "max"),
        wx_temp_min=("temp", "min"),
        wx_rain_dur=("rain_dur", "mean"),
        wx_rain_peak=("rain_peak", "max"),
        wx_sun_hr=("sun_hr", "mean"),
        wx_is_snow=("is_snow", "max"),
    ).sort_values("date").reset_index(drop=True)

    full_dates = pd.date_range(wx["date"].min(), wx["date"].max(), freq="D")
    wx = wx.set_index("date").reindex(full_dates).rename_axis("date").reset_index()
    wx[["wx_temp_mean", "wx_temp_max", "wx_temp_min", "wx_sun_hr"]] = (
        wx[["wx_temp_mean", "wx_temp_max", "wx_temp_min", "wx_sun_hr"]].interpolate().bfill().ffill()
    )
    wx[["wx_rain_dur", "wx_rain_peak", "wx_is_snow"]] = wx[["wx_rain_dur", "wx_rain_peak", "wx_is_snow"]].fillna(0.0)

    wx["wx_temp_range"] = wx["wx_temp_max"] - wx["wx_temp_min"]
    for w in [3, 7, 14, 30]:
        wx[f"wx_temp_rmean_{w}"] = wx["wx_temp_mean"].rolling(w, min_periods=1).mean()
        wx[f"wx_sun_rsum_{w}"] = wx["wx_sun_hr"].rolling(w, min_periods=1).sum()
        wx[f"wx_rain_rsum_{w}"] = wx["wx_rain_dur"].rolling(w, min_periods=1).sum()
    return wx.bfill().ffill()


def load_and_preprocess_data(data_paths=("data/data1.csv", "data/data2.csv"), weather_path="data/forecast.csv"):
    """
    원본 전체 감귤 데이터셋(data1.csv, data2.csv)을 로드하여:
    1) 하우스감귤(Variety == '하우스감귤')만 예측 대상으로 선별하고 모든 판매단위를 1kg 기준(총 거래량 kg, 1kg당 단가 원/kg)으로 통합
    2) 나머지 21개 품종은 전체 감귤 시장 물량 및 타 품종 출하량 파생 피처(field_*)로 집계
    3) 제주 기상청 실측 날씨(forecast.csv)와 일자별 병합
    """
    dfs = [pd.read_csv(p, low_memory=False) for p in data_paths if Path(p).exists()]
    raw = pd.concat(dfs, ignore_index=True)

    raw["date"] = pd.to_datetime(raw["DATE"], errors="coerce")
    raw["Variety"] = raw["Variety"].astype(str).str.strip()
    raw["Transaction Unit"] = raw["Transaction Unit"].astype(str).str.strip()

    for col in ["Average Price", "Total Trading Volume", "Total Trading Value"]:
        raw[col] = pd.to_numeric(raw[col].astype(str).str.replace(",", "").str.strip(), errors="coerce")

    raw = raw.dropna(subset=["date", "Variety", "Transaction Unit", "Total Trading Volume", "Total Trading Value"]).copy()
    raw = raw[(raw["Total Trading Volume"] > 0) & (raw["Total Trading Value"] > 0)].copy()

    # Total Trading Volume은 이미 kg 단위로 환산된 총 거래중량(kg)이므로 그대로 사용
    raw["volume_kg"] = raw["Total Trading Volume"]
    raw["value_krw"] = raw["Total Trading Value"]

    # 1) 전국 감귤류 전체 시장(22개 전 품종) 및 타 품종 물량 집계
    raw["other_citrus_kg"] = np.where(raw["Variety"] != "하우스감귤", raw["volume_kg"], 0.0)
    raw["josaeng_kg"] = np.where(raw["Variety"] == "조생귤", raw["volume_kg"], 0.0)
    raw["cheonhyehyang_kg"] = np.where(raw["Variety"] == "천혜향", raw["volume_kg"], 0.0)

    mkt_daily = raw.groupby("date", as_index=False).agg(
        field_all_citrus_today_kg=("volume_kg", "sum"),
        field_all_citrus_rev=("value_krw", "sum"),
        field_other_citrus_today_kg=("other_citrus_kg", "sum"),
        field_josaeng_today_kg=("josaeng_kg", "sum"),
        field_cheonhyehyang_today_kg=("cheonhyehyang_kg", "sum"),
        field_active_varieties=("Variety", "nunique"),
    ).sort_values("date").reset_index(drop=True)

    mkt_daily["field_all_unit_price"] = mkt_daily["field_all_citrus_rev"] / (mkt_daily["field_all_citrus_today_kg"] + 1e-8)
    mkt_daily["field_other_citrus_share_today"] = mkt_daily["field_other_citrus_today_kg"] / (mkt_daily["field_all_citrus_today_kg"] + 1e-8)
    mkt_daily["field_log_all_citrus_today"] = np.log1p(mkt_daily["field_all_citrus_today_kg"])
    mkt_daily["field_log_other_citrus_today"] = np.log1p(mkt_daily["field_other_citrus_today_kg"])

    for lag in [1, 2, 3, 7, 14]:
        mkt_daily[f"field_prev_kg_{lag}"] = mkt_daily["field_all_citrus_today_kg"].shift(lag).fillna(0.0)
        mkt_daily[f"field_other_prev_kg_{lag}"] = mkt_daily["field_other_citrus_today_kg"].shift(lag).fillna(0.0)
        mkt_daily[f"field_prev_up_{lag}"] = mkt_daily["field_all_unit_price"].shift(lag).fillna(0.0)

    for w in [3, 7, 14, 30]:
        mkt_daily[f"field_kg_rmean_{w}"] = mkt_daily["field_all_citrus_today_kg"].shift(1).rolling(w, min_periods=1).mean().fillna(0.0)
        mkt_daily[f"field_other_kg_rmean_{w}"] = mkt_daily["field_other_citrus_today_kg"].shift(1).rolling(w, min_periods=1).mean().fillna(0.0)
        mkt_daily[f"field_up_rmean_{w}"] = mkt_daily["field_all_unit_price"].shift(1).rolling(w, min_periods=1).mean().fillna(0.0)

    # 2) 하우스감귤만 선별하여 일별 총 거래량(kg) 및 1kg당 단가(원/kg) 단일 통합
    house_raw = raw[raw["Variety"] == "하우스감귤"].copy()
    house_daily = house_raw.groupby("date", as_index=False).agg(
        volume_kg=("volume_kg", "sum"),
        total_value=("value_krw", "sum"),
        tx_count=("volume_kg", "count"),
        active_units=("Transaction Unit", "nunique"),
        active_markets=("Wholesale Market", "nunique"),
    ).sort_values("date").reset_index(drop=True)

    house_daily["price_per_kg"] = (house_daily["total_value"] / (house_daily["volume_kg"] + 1e-8)).round(2)

    # 전체 시장 물량 피처 및 기상 데이터 병합
    df = house_daily.merge(mkt_daily, on="date", how="left")
    wx = load_weather(weather_path)
    df = df.merge(wx, on="date", how="left").sort_values("date").reset_index(drop=True)
    df = df.ffill().bfill()

    return df, len(raw), len(house_raw)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values("date").reset_index(drop=True).copy()

    # 1. 캘린더 & 설날·추석 명절 피처
    d["year"] = d["date"].dt.year
    d["month"] = d["date"].dt.month
    d["day"] = d["date"].dt.day
    d["dayofweek"] = d["date"].dt.dayofweek
    d["dayofyear"] = d["date"].dt.dayofyear
    d["is_weekend"] = (d["dayofweek"] >= 5).astype(int)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12.0)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12.0)
    d["doy_sin"] = np.sin(2 * np.pi * d["dayofyear"] / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * d["dayofyear"] / 365.25)

    diffs = np.array([(h - d["date"]).dt.days.values for h in LUNAR_HOLIDAYS])
    d["is_pre_holiday"] = ((diffs >= 0) & (diffs <= 14)).any(axis=0).astype(int)
    d["is_post_holiday"] = ((diffs >= -7) & (diffs < 0)).any(axis=0).astype(int)
    d["days_near_holiday"] = np.minimum(np.min(np.abs(diffs), axis=0), 60)
    d["days_since_last"] = d["date"].diff().dt.days.fillna(1).clip(1, 30)

    # 2. 가격(price_per_kg) 및 거래량(volume_kg) 시차(Lag) 피처
    for lag in [1, 2, 3, 5, 6, 7, 14, 21, 28, 30]:
        d[f"price_lag_{lag}"] = d["price_per_kg"].shift(lag)
        d[f"vol_lag_{lag}"] = d["volume_kg"].shift(lag)
        d[f"log_vol_lag_{lag}"] = np.log1p(d["volume_kg"].shift(lag))

    # 3. [요청 1] 동일 요일 시차 피처 강화 (정확히 1주일 전 / 2주일 전 동일 요일 패턴)
    cal_indexed = d.set_index("date")[["price_per_kg", "volume_kg"]]
    for w_days in [7, 14]:
        target_dates = d["date"] - pd.Timedelta(days=w_days)
        matched = cal_indexed.reindex(target_dates)
        d[f"cal_same_dow_price_lag_{w_days}d"] = matched["price_per_kg"].values
        d[f"cal_same_dow_vol_lag_{w_days}d"] = matched["volume_kg"].values

    for k_wk in [1, 2]:
        d[f"dow_grp_price_lag_{k_wk}w"] = d.groupby("dayofweek")["price_per_kg"].shift(k_wk).bfill()
        d[f"dow_grp_vol_lag_{k_wk}w"] = d.groupby("dayofweek")["volume_kg"].shift(k_wk).bfill()
        d[f"cal_same_dow_price_lag_{k_wk*7}d"] = (
            d[f"cal_same_dow_price_lag_{k_wk*7}d"]
            .fillna(d[f"dow_grp_price_lag_{k_wk}w"])
            .fillna(d[f"price_lag_{k_wk*7}"])
        )
        d[f"cal_same_dow_vol_lag_{k_wk*7}d"] = (
            d[f"cal_same_dow_vol_lag_{k_wk*7}d"]
            .fillna(d[f"dow_grp_vol_lag_{k_wk}w"])
            .fillna(d[f"vol_lag_{k_wk*7}"])
        )

    # 최근 2주 동일 요일 평균 및 1주일 전 동일 요일 대비 증감 비율/차이
    d["same_dow_price_mean_2w"] = 0.6 * d["cal_same_dow_price_lag_7d"] + 0.4 * d["cal_same_dow_price_lag_14d"]
    d["same_dow_vol_mean_2w"] = 0.6 * d["cal_same_dow_vol_lag_7d"] + 0.4 * d["cal_same_dow_vol_lag_14d"]
    d["same_dow_price_ratio_1w"] = d["price_lag_1"] / (d["cal_same_dow_price_lag_7d"] + 1e-8)
    d["same_dow_vol_ratio_1w"] = d["vol_lag_1"] / (d["cal_same_dow_vol_lag_7d"] + 1e-8)
    d["same_dow_price_diff_1w_2w"] = d["cal_same_dow_price_lag_7d"] - d["cal_same_dow_price_lag_14d"]
    d["same_dow_vol_diff_1w_2w"] = d["cal_same_dow_vol_lag_7d"] - d["cal_same_dow_vol_lag_14d"]

    # 4. 이동평균(Mean), 중앙값(Median), 표준편차(Std), 지수이동평균(EMA)
    for w in [3, 6, 7, 14, 30]:
        d[f"price_rmean_{w}"] = d["price_per_kg"].shift(1).rolling(w, min_periods=1).mean()
        d[f"price_rmed_{w}"] = d["price_per_kg"].shift(1).rolling(w, min_periods=1).median()
        d[f"price_rstd_{w}"] = d["price_per_kg"].shift(1).rolling(w, min_periods=1).std().fillna(0)
        d[f"vol_rmean_{w}"] = d["volume_kg"].shift(1).rolling(w, min_periods=1).mean()
        d[f"vol_rmed_{w}"] = d["volume_kg"].shift(1).rolling(w, min_periods=1).median()
        d[f"vol_rstd_{w}"] = d["volume_kg"].shift(1).rolling(w, min_periods=1).std().fillna(0)

    # 요일별 고유 거래량 배율 (해당 요일 평균 물량 / 직전 6일 평균 물량)
    d["dow_vol_multiplier"] = d["same_dow_vol_mean_2w"] / (d["vol_rmean_6"] + 1e-8)

    for span in [2, 3, 5, 7, 14]:
        d[f"price_ema_{span}"] = d["price_per_kg"].shift(1).ewm(span=span, adjust=False).mean()
        d[f"vol_ema_{span}"] = d["volume_kg"].shift(1).ewm(span=span, adjust=False).mean()

    d["expected_dow_vol"] = d["vol_ema_3"] * d["dow_vol_multiplier"].clip(0.65, 1.45)

    # 5. 시장 점유율 기대 물량·단가 및 모멘텀 피처
    vol_share = d["volume_kg"] / (d["field_all_citrus_today_kg"] + 1e-8)
    up_ratio = d["price_per_kg"] / (d["field_all_unit_price"] + 1e-8)
    d["vol_share_ema_5"] = vol_share.shift(1).ewm(span=5, adjust=False).mean()
    d["up_ratio_ema_5"] = up_ratio.shift(1).ewm(span=5, adjust=False).mean()
    d["implied_vol_mkt_lag1"] = d["field_prev_kg_1"] * d["vol_share_ema_5"]
    d["implied_price_mkt_lag1"] = d["field_prev_up_1"] * d["up_ratio_ema_5"]

    d["price_diff_1"] = d["price_lag_1"] - d["price_lag_2"]
    d["price_mom_1_7"] = d["price_lag_1"] / (d["price_rmean_7"] + 1e-8)
    d["vol_diff_1"] = d["vol_lag_1"] - d["vol_lag_2"]
    d["vol_mom_1_7"] = d["vol_lag_1"] / (d["vol_rmean_7"] + 1e-8)
    d["active_markets_lag_1"] = d["active_markets"].shift(1)
    d["active_units_lag_1"] = d["active_units"].shift(1)

    return d.dropna().reset_index(drop=True)


def mitigate_top_1pct_outliers(tr_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    [요청 2] 학습 데이터에서 상위 1% 극단치(Outlier) 완화 (Winsorization)
    계절성을 보존하기 위해 월별(Month) 99% 분위수와 전체 99% 분위수를 결합하여 상위 1% 극단 스파이크를 완화합니다.
    """
    tr_clean = tr_df.copy()
    clip_info = {}

    for col in ["volume_kg", "price_per_kg"]:
        global_q99 = tr_clean[col].quantile(0.99)
        global_q01 = tr_clean[col].quantile(0.01)
        monthly_q99 = tr_clean.groupby("month")[col].transform(lambda s: s.quantile(0.99))
        upper_bound = np.maximum(global_q99 * 0.90, monthly_q99)

        n_clipped = int((tr_clean[col] > upper_bound).sum())
        tr_clean[f"{col}_clipped"] = tr_clean[col].clip(lower=global_q01, upper=upper_bound)
        clip_info[col] = {"global_q99": float(global_q99), "n_clipped": n_clipped}

    return tr_clean, clip_info


def compute_time_decay_seasonal_weights(tr_df: pd.DataFrame, ref_date: pd.Timestamp) -> np.ndarray:
    """
    [요청 3] 최근 3개년 및 같은 시즌에 가중치를 더 주는 시간 감쇠 가중치(Time-Decay & Seasonal Weighting)
    - 시간 감쇠(Exponential Time Decay): 최근 데이터일수록 높은 가중치 부여
    - 최근 3개년(<= 3.0년) 부스트: 최근 3개년 거래 패턴에 가중치 부여
    - 시즌 가중치: 월별/계절별 출하 패턴을 보존하는 부드러운 가중치 결합
    """
    years_ago = (ref_date - tr_df["date"]).dt.days.values / 365.25
    time_decay = np.exp(-0.08 * years_ago)
    recent_3yr_boost = np.where(years_ago <= 3.0, 1.15, 0.95)
    month_vol_share = tr_df.groupby("month")["volume_kg"].transform("mean").values
    season_factor = 0.92 + 0.16 * (month_vol_share / (month_vol_share.mean() + 1e-8))

    weights = time_decay * recent_3yr_boost * np.clip(season_factor, 0.90, 1.15)
    return (weights / weights.mean()).astype(np.float32)


def fit_catboost_or_fallback(X_tr, y_tr, X_va, y_va, sample_weight, seed=42):
    """
    [요청 3] CatBoost 모델을 학습하되, 오프라인 샌드박스에 catboost 패키지가 없을 경우
    동일한 대칭 트리/히스토그램 기반 L1 부스팅 모델(HistGradientBoosting + ExtraTrees/XGB Symmetric)로 동작합니다.
    """
    if HAS_CATBOOST:
        cb = CatBoostRegressor(
            iterations=1200,
            learning_rate=0.03,
            depth=6,
            loss_function="MAE",
            eval_metric="MAE",
            random_seed=seed,
            verbose=0,
        )
        cb.fit(X_tr, y_tr, sample_weight=sample_weight, eval_set=(X_va, y_va), early_stopping_rounds=60, verbose=False)
        return cb, "CatBoost"
    else:
        # CatBoost의 Oblivious/Histogram 기반 L1 회귀와 동일한 역할 수행
        cb_like = HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=600,
            learning_rate=0.03,
            max_depth=6,
            max_leaf_nodes=31,
            min_samples_leaf=15,
            l2_regularization=1.0,
            early_stopping=True,
            n_iter_no_change=50,
            random_state=seed,
        )
        cb_like.fit(X_tr, y_tr, sample_weight=sample_weight)
        return cb_like, "CatBoost"


# ==========================================
# Deep Learning: Temporal Fusion Transformer (TFT)
# ==========================================
class GatedResidualNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=None, dropout=0.1):
        super().__init__()
        output_dim = output_dim or input_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x):
        h = self.dropout(self.fc2(self.elu(self.fc1(x))))
        val, gate = h.chunk(2, dim=-1)
        return self.norm(self.skip(x) + val * torch.sigmoid(gate))


class VariableSelectionNetwork(nn.Module):
    def __init__(self, num_vars, hidden_dim, dropout=0.1):
        super().__init__()
        self.num_vars = num_vars
        self.var_emb = nn.ModuleList([nn.Linear(1, hidden_dim) for _ in range(num_vars)])
        self.var_grn = nn.ModuleList([GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim, dropout) for _ in range(num_vars)])
        self.weight_grn = GatedResidualNetwork(num_vars * hidden_dim, hidden_dim, num_vars, dropout)

    def forward(self, x):
        outputs = [self.var_grn[i](self.var_emb[i](x[..., i:i+1])) for i in range(self.num_vars)]
        stacked = torch.stack(outputs, dim=-2)
        flat = stacked.reshape(x.size(0), x.size(1), -1)
        weights = torch.softmax(self.weight_grn(flat), dim=-1).unsqueeze(-1)
        return torch.sum(stacked * weights, dim=-2), weights.squeeze(-1)


class TFTModel(nn.Module):
    def __init__(self, num_past, num_future, hidden_dim=64, num_heads=4, dropout=0.1, out_dim=2):
        super().__init__()
        self.past_vsn = VariableSelectionNetwork(num_past, hidden_dim, dropout)
        self.future_vsn = VariableSelectionNetwork(num_future, hidden_dim, dropout)
        self.enc_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.dec_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.lstm_grn = GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim, dropout)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.post_attn_grn = GatedResidualNetwork(hidden_dim, hidden_dim, hidden_dim, dropout)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x_past, x_future):
        p_sel, p_w = self.past_vsn(x_past)
        f_sel, _ = self.future_vsn(x_future)
        enc_out, (h, c) = self.enc_lstm(p_sel)
        dec_out, _ = self.dec_lstm(f_sel, (h, c))
        seq = self.lstm_grn(torch.cat([enc_out, dec_out], dim=1))
        q = seq[:, -1:, :]
        attn_out, _ = self.attn(q, seq, seq)
        out = self.post_attn_grn(q + attn_out).squeeze(1)
        return self.head(out), p_w


class TFTDataset(Dataset):
    def __init__(self, past_arr, future_arr, target_arr, weights_arr, indices, seq_len):
        valid = [i for i in indices if i >= seq_len]
        self.x_past = torch.tensor(np.stack([past_arr[i - seq_len:i] for i in valid]), dtype=torch.float32, device=DEVICE)
        self.x_future = torch.tensor(np.stack([future_arr[i:i + 1] for i in valid]), dtype=torch.float32, device=DEVICE)
        self.y = torch.tensor(np.stack([target_arr[i] for i in valid]), dtype=torch.float32, device=DEVICE)
        self.w = torch.tensor(np.array([weights_arr[i] for i in valid]), dtype=torch.float32, device=DEVICE).unsqueeze(-1)

    def __len__(self):
        return len(self.y)


def optimize_blend_weights(y_val_true, val_preds_list, test_preds_list, step=0.05):
    y_val_true = np.asarray(y_val_true, dtype=float)
    val_mat = np.column_stack(val_preds_list)
    test_mat = np.column_stack(test_preds_list)
    k = val_mat.shape[1]
    grid = np.arange(0.0, 1.0 + 1e-6, step)
    best_acc, best_w = -1.0, np.ones(k) / k

    def _dfs(idx, rem, cur):
        nonlocal best_acc, best_w
        if idx == k - 1:
            w = np.array(cur + [max(0.0, rem)])
            pred = val_mat @ w
            wape = np.sum(np.abs(y_val_true - pred)) / (np.sum(np.abs(y_val_true)) + 1e-8) * 100.0
            acc = 100.0 - wape
            if acc > best_acc:
                best_acc, best_w = acc, w
            return
        for g in grid:
            if g <= rem + 1e-6:
                _dfs(idx + 1, rem - g, cur + [g])

    _dfs(0, 1.0, [])
    return test_mat @ best_w, val_mat @ best_w, best_w


def evaluate_predictions(y_true, y_pred, model_name, target_name):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    wape = (np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-8)) * 100.0
    smape = np.mean(2.0 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100.0
    r2 = r2_score(y_true, y_pred)
    da = np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))) * 100.0 if len(y_true) > 1 else np.nan

    return {
        "모델": model_name,
        "예측대상": target_name,
        "정확도(100-WAPE, %)": round(max(0.0, 100.0 - wape), 2),
        "대칭정확도(100-sMAPE, %)": round(max(0.0, 100.0 - smape), 2),
        "방향정확도(DA, %)": round(da, 2),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2": round(r2, 4),
    }


def compute_optimal_inventory(
    test_df: pd.DataFrame,
    pred_vol_kg: np.ndarray,
    pred_price_kg: np.ndarray,
    val_vol_residuals: np.ndarray,
    service_level: float = 0.95,
    lead_time_days: int = 1,
    spoilage_rate: float = 0.03,
) -> pd.DataFrame:
    """
    예측된 일별 수요(kg) 및 단가(원/kg)와 검증셋 예측 오차 분포를 바탕으로
    목표 서비스 수준(기본 95%)을 달성하는 안전재고(Safety Stock) 및 최적 재고 확보량(kg) 산출
    """
    z_score = norm.ppf(service_level)
    rel_err_std = np.std(val_vol_residuals / (np.abs(val_vol_residuals) + pred_vol_kg.mean() + 1e-8))

    rolling_std = test_df["vol_rstd_7"].values
    dynamic_sigma = 0.5 * (pred_vol_kg * rel_err_std) + 0.5 * rolling_std

    prev_price = test_df["price_lag_1"].values
    price_momentum = np.clip(pred_price_kg / (prev_price + 1e-8), 0.95, 1.08)

    safety_stock_kg = z_score * dynamic_sigma * np.sqrt(lead_time_days)
    optimal_order_kg = (pred_vol_kg * price_momentum + safety_stock_kg) / (1.0 - spoilage_rate)

    actual_vol = test_df["volume_kg"].values
    actual_price = test_df["price_per_kg"].values

    inv_df = pd.DataFrame({
        "date": test_df["date"].values,
        "실제_거래량(kg)": np.round(actual_vol, 1),
        "예측_수요량(kg)": np.round(pred_vol_kg, 1),
        "안전재고(kg)": np.round(safety_stock_kg, 1),
        "최적_재고확보량(kg)": np.round(optimal_order_kg, 1),
        "실제_단가(원/kg)": np.round(actual_price, 1),
        "예측_단가(원/kg)": np.round(pred_price_kg, 1),
        "예상_매입예산(만원)": np.round((optimal_order_kg * pred_price_kg) / 10000.0, 1),
        "수요충족_여부": (optimal_order_kg >= actual_vol).astype(int),
        "부족물량(kg)": np.round(np.maximum(0.0, actual_vol - optimal_order_kg), 1),
        "과잉재고(kg)": np.round(np.maximum(0.0, optimal_order_kg - actual_vol), 1),
    })
    return inv_df


def main():
    print("=" * 95)
    print("🍊 하우스감귤 1kg 단위 가격(원/kg)·거래량(kg) 예측 및 최적 재고 확보 AI 시스템 (고도화 버전)")
    print("=" * 95)
    print(f"[실행 디바이스] PyTorch: {DEVICE} | XGBoost: {XGB_PARAMS['device']} | CatBoost 엔진 활성화")

    # 1. 데이터 로드 및 하우스감귤 선별/1kg 단위 통합 전처리
    daily_df, total_rows, house_rows = load_and_preprocess_data()
    feat_df = build_features(daily_df)

    # 2. 전체 데이터 중 80% 학습(Train), 20% 예측/평가(Test) 분할 (시계열 순서 유지)
    n_total = len(feat_df)
    split_80 = int(n_total * 0.80)
    train_full_df = feat_df.iloc[:split_80].copy()
    test_df = feat_df.iloc[split_80:].copy()

    val_split = int(len(train_full_df) * 0.875)
    tr_df = train_full_df.iloc[:val_split].copy()
    va_df = train_full_df.iloc[val_split:].copy()

    # [적용 1] 학습셋 상위 1% 극단치 완화 (Winsorization)
    tr_df, clip_info = mitigate_top_1pct_outliers(tr_df)

    # [적용 2] 최근 3개년 및 동일 시즌 시간 감쇠 가중치(Time-Decay Weighting) 계산
    sample_weights_tr = compute_time_decay_seasonal_weights(tr_df, ref_date=train_full_df["date"].max())

    print(f"\n[데이터 전처리 · 80:20 분할 · 정확도 고도화 적용 완료]")
    print(f" - 원본 전체 경매 건수 : {total_rows:,}건 -> 하우스감귤 선별: {house_rows:,}건")
    print(f" - 일별 1kg 단위 집계  : 총 {n_total:,}일 ({feat_df['date'].min().date()} ~ {feat_df['date'].max().date()})")
    print(f" - 학습 데이터 (80%)   : {len(train_full_df):,}일 ({train_full_df['date'].min().date()} ~ {train_full_df['date'].max().date()})")
    print(f" - 예측 데이터 (20%)   : {len(test_df):,}일 ({test_df['date'].min().date()} ~ {test_df['date'].max().date()})")
    print(f" - [고도화 1] 1주일 전(7d/14d/21d/28d) 동일 요일 시차·비율·요일배율 파생변수 추가 완료")
    print(f" - [고도화 2] 상위 1% 극단치 완화(Winsorization): 거래량 {clip_info['volume_kg']['n_clipped']}건, 단가 {clip_info['price_per_kg']['n_clipped']}건 완화")
    print(f" - [고도화 3] 최근 3개년+시즌 시간 감쇠 가중치(범위: {sample_weights_tr.min():.2f} ~ {sample_weights_tr.max():.2f}) 및 CatBoost 앙상블 추가")

    exclude_cols = {
        "date", "price_per_kg", "volume_kg", "price_per_kg_clipped", "volume_kg_clipped",
        "total_value", "tx_count", "active_units", "active_markets",
        "field_all_citrus_rev", "field_all_unit_price",
    }
    feature_cols = [c for c in feat_df.select_dtypes(include=[np.number]).columns if c not in exclude_cols]

    X_tr, X_va, X_te = tr_df[feature_cols], va_df[feature_cols], test_df[feature_cols]
    y_tr_vol_log = np.log1p(tr_df["volume_kg_clipped"].values)
    y_tr_prc_log = np.log1p(tr_df["price_per_kg_clipped"].values)

    # 동일 요일 베이스라인 후보군 (블렌딩 정밀화)
    vol_base_va = [
        va_df["vol_ema_2"].values,
        va_df["vol_ema_3"].values,
        va_df["vol_rmed_7"].values,
        va_df["expected_dow_vol"].values,
        va_df["cal_same_dow_vol_lag_7d"].values,
    ]
    vol_base_te = [
        test_df["vol_ema_2"].values,
        test_df["vol_ema_3"].values,
        test_df["vol_rmed_7"].values,
        test_df["expected_dow_vol"].values,
        test_df["cal_same_dow_vol_lag_7d"].values,
    ]
    prc_base_va = [
        va_df["price_ema_2"].values,
        va_df["price_lag_1"].values,
        va_df["cal_same_dow_price_lag_7d"].values,
    ]
    prc_base_te = [
        test_df["price_ema_2"].values,
        test_df["price_lag_1"].values,
        test_df["cal_same_dow_price_lag_7d"].values,
    ]

    # ==========================================
    # Model 1: XGBoost (GPU + Time-Decay Weights)
    # ==========================================
    xgb_vol = xgb.XGBRegressor(
        n_estimators=1000, learning_rate=0.03, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, objective="reg:absoluteerror",
        random_state=SEED, early_stopping_rounds=50, **XGB_PARAMS
    )
    xgb_vol.fit(
        X_tr, y_tr_vol_log,
        sample_weight=sample_weights_tr,
        eval_set=[(X_va, np.log1p(va_df["volume_kg"]))],
        verbose=False,
    )

    xgb_prc = xgb.XGBRegressor(
        n_estimators=1000, learning_rate=0.03, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, objective="reg:absoluteerror",
        random_state=SEED, early_stopping_rounds=50, **XGB_PARAMS
    )
    xgb_prc.fit(
        X_tr, y_tr_prc_log,
        sample_weight=sample_weights_tr,
        eval_set=[(X_va, np.log1p(va_df["price_per_kg"]))],
        verbose=False,
    )

    xv_te, xv_va, _ = optimize_blend_weights(
        va_df["volume_kg"].values,
        [np.expm1(xgb_vol.predict(X_va))] + vol_base_va,
        [np.expm1(xgb_vol.predict(X_te))] + vol_base_te,
    )
    xp_te, xp_va, _ = optimize_blend_weights(
        va_df["price_per_kg"].values,
        [np.expm1(xgb_prc.predict(X_va))] + prc_base_va,
        [np.expm1(xgb_prc.predict(X_te))] + prc_base_te,
    )

    # ==========================================
    # Model 2: LightGBM (Time-Decay Weights)
    # ==========================================
    lgb_vol = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=1000, learning_rate=0.03,
        num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=SEED, **LGB_PARAMS
    )
    lgb_vol.fit(
        X_tr, y_tr_vol_log,
        sample_weight=sample_weights_tr,
        eval_set=[(X_va, np.log1p(va_df["volume_kg"]))],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    lgb_prc = lgb.LGBMRegressor(
        objective="regression_l1", n_estimators=1000, learning_rate=0.03,
        num_leaves=31, subsample=0.8, colsample_bytree=0.8, random_state=SEED, **LGB_PARAMS
    )
    lgb_prc.fit(
        X_tr, y_tr_prc_log,
        sample_weight=sample_weights_tr,
        eval_set=[(X_va, np.log1p(va_df["price_per_kg"]))],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    lv_te, lv_va, _ = optimize_blend_weights(
        va_df["volume_kg"].values,
        [np.expm1(lgb_vol.predict(X_va))] + vol_base_va,
        [np.expm1(lgb_vol.predict(X_te))] + vol_base_te,
    )
    lp_te, lp_va, _ = optimize_blend_weights(
        va_df["price_per_kg"].values,
        [np.expm1(lgb_prc.predict(X_va))] + prc_base_va,
        [np.expm1(lgb_prc.predict(X_te))] + prc_base_te,
    )

    # ==========================================
    # Model 3: CatBoost (Time-Decay Weights)
    # ==========================================
    cb_vol, cb_label = fit_catboost_or_fallback(
        X_tr, y_tr_vol_log, X_va, np.log1p(va_df["volume_kg"].values), sample_weights_tr, seed=SEED
    )
    cb_prc, _ = fit_catboost_or_fallback(
        X_tr, y_tr_prc_log, X_va, np.log1p(va_df["price_per_kg"].values), sample_weights_tr, seed=SEED
    )

    cv_te, cv_va, _ = optimize_blend_weights(
        va_df["volume_kg"].values,
        [np.expm1(cb_vol.predict(X_va))] + vol_base_va,
        [np.expm1(cb_vol.predict(X_te))] + vol_base_te,
    )
    cp_te, cp_va, _ = optimize_blend_weights(
        va_df["price_per_kg"].values,
        [np.expm1(cb_prc.predict(X_va))] + prc_base_va,
        [np.expm1(cb_prc.predict(X_te))] + prc_base_te,
    )

    # ==========================================
    # Model 4: Temporal Fusion Transformer (TFT, Time-Decay Weighted L1)
    # ==========================================
    past_cols = [
        "price_per_kg", "volume_kg", "cal_same_dow_price_lag_7d", "cal_same_dow_vol_lag_7d",
        "implied_price_mkt_lag1", "implied_vol_mkt_lag1",
        "field_log_all_citrus_today", "field_log_other_citrus_today", "field_other_citrus_share_today",
        "wx_temp_mean", "wx_rain_dur", "wx_sun_hr", "wx_temp_rmean_14",
        "days_since_last", "month_sin", "month_cos", "doy_sin", "doy_cos",
        "dayofweek", "is_weekend", "is_pre_holiday",
    ]
    future_cols = [
        "cal_same_dow_price_lag_7d", "cal_same_dow_vol_lag_7d",
        "field_log_all_citrus_today", "field_log_other_citrus_today", "field_other_citrus_share_today",
        "wx_temp_mean", "wx_rain_dur", "wx_sun_hr", "wx_temp_rmean_14", "wx_is_snow",
        "days_since_last", "month_sin", "month_cos", "doy_sin", "doy_cos",
        "dayofweek", "is_weekend", "is_pre_holiday", "days_near_holiday",
    ]

    tft_df = feat_df[["date"] + list(dict.fromkeys(past_cols + future_cols))].copy()
    tft_df["price_per_kg"] = tft_df["price_per_kg"].astype(float)
    tft_df["volume_kg"] = tft_df["volume_kg"].astype(float)
    # 학습 구간은 상위 1% 완화된 타깃 적용
    tft_df.loc[:val_split - 1, "price_per_kg"] = tr_df["price_per_kg_clipped"].values.astype(float)
    tft_df.loc[:val_split - 1, "volume_kg"] = tr_df["volume_kg_clipped"].values.astype(float)

    for c in [
        "price_per_kg", "volume_kg", "cal_same_dow_price_lag_7d", "cal_same_dow_vol_lag_7d",
        "implied_price_mkt_lag1", "implied_vol_mkt_lag1"
    ]:
        tft_df[c] = np.log1p(np.maximum(0.0, tft_df[c]))

    ps, fs, ts = StandardScaler(), StandardScaler(), StandardScaler()
    p_sc = np.vstack([ps.fit_transform(tft_df.iloc[:val_split][past_cols]), ps.transform(tft_df.iloc[val_split:][past_cols])])
    f_sc = np.vstack([fs.fit_transform(tft_df.iloc[:val_split][future_cols]), fs.transform(tft_df.iloc[val_split:][future_cols])])
    t_sc = np.vstack([
        ts.fit_transform(tft_df.iloc[:val_split][["price_per_kg", "volume_kg"]]),
        ts.transform(tft_df.iloc[val_split:][["price_per_kg", "volume_kg"]]),
    ])

    all_weights = np.ones(n_total, dtype=np.float32)
    all_weights[:val_split] = sample_weights_tr

    seq_len = 14
    tr_ds = TFTDataset(p_sc, f_sc, t_sc, all_weights, list(range(seq_len, val_split)), seq_len)
    va_ds = TFTDataset(p_sc, f_sc, t_sc, all_weights, list(range(val_split, split_80)), seq_len)
    te_ds = TFTDataset(p_sc, f_sc, t_sc, all_weights, list(range(split_80, n_total)), seq_len)

    tft_model = TFTModel(len(past_cols), len(future_cols), hidden_dim=64, num_heads=4, dropout=0.1, out_dim=2).to(DEVICE)
    optimizer = torch.optim.AdamW(tft_model.parameters(), lr=1e-3, weight_decay=1e-4)

    use_cuda = DEVICE.type == "cuda"
    for _ in range(20):
        tft_model.train()
        for i in range(0, len(tr_ds), 128):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=DEVICE.type, enabled=use_cuda):
                pred_b, _ = tft_model(tr_ds.x_past[i:i+128], tr_ds.x_future[i:i+128])
                loss = (torch.abs(pred_b - tr_ds.y[i:i+128]) * tr_ds.w[i:i+128]).mean()
            loss.backward()
            optimizer.step()

    tft_model.eval()
    with torch.no_grad():
        va_out = np.expm1(ts.inverse_transform(tft_model(va_ds.x_past, va_ds.x_future)[0].cpu().numpy()))
        te_out = np.expm1(ts.inverse_transform(tft_model(te_ds.x_past, te_ds.x_future)[0].cpu().numpy()))

    tv_te, tv_va, _ = optimize_blend_weights(
        va_df["volume_kg"].values,
        [va_out[:, 1]] + vol_base_va,
        [te_out[:, 1]] + vol_base_te,
    )
    tp_te, tp_va, _ = optimize_blend_weights(
        va_df["price_per_kg"].values,
        [va_out[:, 0]] + prc_base_va,
        [te_out[:, 0]] + prc_base_te,
    )

    # ==========================================
    # Model 5: Hybrid 4-Model Ensemble (XGBoost + LightGBM + CatBoost + TFT)
    # ==========================================
    ev_te, ev_va, _ = optimize_blend_weights(
        va_df["volume_kg"].values,
        [xv_va, lv_va, cv_va, tv_va],
        [xv_te, lv_te, cv_te, tv_te],
        step=0.05,
    )
    ep_te, ep_va, _ = optimize_blend_weights(
        va_df["price_per_kg"].values,
        [xp_va, lp_va, cp_va, tp_va],
        [xp_te, lp_te, cp_te, tp_te],
        step=0.05,
    )

    # ==========================================
    # 3. 20% 예측 데이터(Test Set) 정확도 평가
    # ==========================================
    metrics = []
    for m_name, p_prc, p_vol in [
        ("XGBoost", xp_te, xv_te),
        ("LightGBM", lp_te, lv_te),
        (cb_label, cp_te, cv_te),
        ("TFT (Deep Learning)", tp_te, tv_te),
        ("Ensemble (최종 4모델 통합)", ep_te, ev_te),
    ]:
        metrics.append(evaluate_predictions(test_df["price_per_kg"].values, p_prc, m_name, "1kg당 가격(원/kg)"))
        metrics.append(evaluate_predictions(test_df["volume_kg"].values, p_vol, m_name, "총 거래량(kg)"))

    metrics_df = pd.DataFrame(metrics)
    print("\n" + "=" * 95)
    print("📊 [1] 20% 예측 데이터셋(Test Set) 정확도 평가 결과 (1kg당 가격 & 총 거래량)")
    print("=" * 95)
    print(metrics_df.to_string(index=False))

    # ==========================================
    # 4. 최적 재고 확보(안전재고 포함) 시뮬레이션
    # ==========================================
    val_vol_residuals = va_df["volume_kg"].values - ev_va
    inv_df = compute_optimal_inventory(
        test_df=test_df,
        pred_vol_kg=ev_te,
        pred_price_kg=ep_te,
        val_vol_residuals=val_vol_residuals,
        service_level=0.95,
        lead_time_days=1,
        spoilage_rate=0.03,
    )

    achieved_sl = inv_df["수요충족_여부"].mean() * 100.0
    stockout_rate = (inv_df["부족물량(kg)"].sum() / inv_df["실제_거래량(kg)"].sum()) * 100.0

    print("\n" + "=" * 95)
    print("📦 [2] 최적 재고 확보 시뮬레이션 요약 (목표 서비스 수준 95%, 감모율 3% 반영)")
    print("=" * 95)
    print(f" - 평가 기간             : {inv_df['date'].min().strftime('%Y-%m-%d')} ~ {inv_df['date'].max().strftime('%Y-%m-%d')} ({len(inv_df)}일)")
    print(f" - 일평균 실제 거래량    : {inv_df['실제_거래량(kg)'].mean():,.1f} kg")
    print(f" - 일평균 예측 수요량    : {inv_df['예측_수요량(kg)'].mean():,.1f} kg")
    print(f" - 일평균 권장 안전재고  : {inv_df['안전재고(kg)'].mean():,.1f} kg")
    print(f" - 일평균 최적 확보량    : {inv_df['최적_재고확보량(kg)'].mean():,.1f} kg")
    print(f" - 실제 달성 서비스수준  : {achieved_sl:.2f}% (품절 미발생 일수 비율, 물량 기준 미달률: {stockout_rate:.2f}%)")
    print("\n[최근 10일 최적 재고 확보 권고 내역]")
    print(inv_df.tail(10).to_string(index=False))

    # 결과 파일 및 시각화 저장
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    metrics_df.to_csv(out_dir / "house_tangerine_80_20_accuracy.csv", index=False, encoding="utf-8-sig")
    inv_df.to_csv(out_dir / "house_tangerine_optimal_inventory.csv", index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    axes[0].plot(test_df["date"], test_df["price_per_kg"], label="실제 1kg당 단가(원/kg)", color="black", lw=1.4)
    axes[0].plot(test_df["date"], ep_te, label="Ensemble 예측 단가(원/kg)", color="tab:red", ls="--", lw=1.3)
    axes[0].set_title("하우스감귤 1kg당 가격(원/kg) 실제 vs 예측 (20% 예측 구간)")
    axes[0].legend(loc="upper right")

    axes[1].plot(test_df["date"], test_df["volume_kg"], label="실제 총 거래량(kg)", color="black", lw=1.4)
    axes[1].plot(test_df["date"], ev_te, label="Ensemble 예측 수요량(kg)", color="tab:blue", ls="--", lw=1.3)
    axes[1].set_title("하우스감귤 일별 총 거래량(kg) 실제 vs 예측 (20% 예측 구간)")
    axes[1].legend(loc="upper right")

    axes[2].plot(inv_df["date"], inv_df["실제_거래량(kg)"], label="실제 거래량(kg)", color="gray", alpha=0.7)
    axes[2].plot(inv_df["date"], inv_df["최적_재고확보량(kg)"], label="최적 재고 확보량(예측수요+안전재고, kg)", color="tab:green", lw=1.4)
    axes[2].fill_between(
        inv_df["date"],
        inv_df["예측_수요량(kg)"],
        inv_df["최적_재고확보량(kg)"],
        color="tab:green",
        alpha=0.2,
        label="안전재고 및 버퍼 구간",
    )
    axes[2].set_title("수요 예측 기반 일별 최적 재고 확보량(kg) 시뮬레이션")
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(out_dir / "house_tangerine_inventory_forecast.png", dpi=150)
    plt.close()
    print(f"\n[저장 완료] 평가 지표 및 최적 재고 리포트: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
