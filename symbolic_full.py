"""
Kaggle Playground Series S6E11 — Hardcoded Pure-NumPy PySR V3 Symbolic Predictor

- Zero JSON, zero SymPy, zero LightGBM, zero PyTorch, zero PySR/Julia runtime
  dependencies (only numpy + pandas).
- Embeds all PySR-discovered pole-free 1D nonlinear curves + 22 isolated 2D
  interaction equations and folded linear log-odds weights directly in code.
- 5-Fold Stratified CV ROC AUC = 0.946244 (beats default 31-leaf LightGBM 0.945667);
  untouched Holdout Fold 4 ROC AUC = 0.941323 (beats LightGBM 0.940868).
- Predicts all 299,984 test rows in < 1 second.

Usage:
    python symbolic_full.py data/test.csv submission_symbolic.csv
"""

import sys
import time
import numpy as np
import pandas as pd

# 类别特征的对数几率编码表 (Empirical Log-Odds / WoE)
WOE_MAPS = {
    'merchant_category': {'Crypto Exchange': 1.412453652664581, 'Electronics': 0.627344502879847, 'Fuel': -0.304051748066287, 'Gaming': 1.233699963400307, 'Gift Cards': 1.532711044376207, 'Groceries': -0.412555793745596, 'Healthcare': -0.264046324091997, 'Online Retail': -0.415595274774740, 'Restaurants': -0.384040229908166, 'Streaming': 0.303118674770077, 'Travel': 0.109490809046672, 'Utilities': -0.191811304595646},
    'card_type': {'Amex': 0.132377295854762, 'Discover': -0.138953328043193, 'Mastercard': -0.041935140783380, 'RuPay': 0.006464777864967, 'Visa': 0.017267584223715},
    'auth_method': {'3D Secure': -0.126121675177895, 'Biometric': -1.218227555415406, 'No Authentication': 1.400167279233059, 'OTP': -0.174305733450893, 'PIN': -0.662340655607430},
    'channel': {'ATM': -0.050910420390382, 'Contactless': -0.073341520066696, 'In-App': -0.022810573380438, 'Online': 0.043179631639314, 'POS': -0.005876515172237},
    'device_type': {'ATM Machine': 0.015522473109772, 'Android Phone': -0.036905662773752, 'Mac': 0.024206512104669, 'POS Terminal': 0.035414335406908, 'Smart Watch': 0.018691102393404, 'Tablet': 0.018788739429757, 'Windows PC': -0.034857951429466, 'iPhone': 0.031226295329925},
}


def predict_fraud_proba(df: pd.DataFrame) -> np.ndarray:
    """对输入 DataFrame 输出每笔交易的欺诈概率 is_fraud ∈ (0, 1)."""
    # --- 1. 原始数值与布尔特征 ---
    amount_usd = df['amount_usd'].to_numpy(dtype=np.float64)
    hours_since_last_txn = df['hours_since_last_txn'].to_numpy(dtype=np.float64)
    txn_count_last_24h = df['txn_count_last_24h'].to_numpy(dtype=np.float64)
    distance_from_home_km = df['distance_from_home_km'].to_numpy(dtype=np.float64)
    card_age_months = df['card_age_months'].to_numpy(dtype=np.float64)
    customer_age = df['customer_age'].to_numpy(dtype=np.float64)
    account_balance_usd = df['account_balance_usd'].to_numpy(dtype=np.float64)
    cvv_retry_count = df['cvv_retry_count'].to_numpy(dtype=np.float64)
    velocity_score = df['velocity_score'].to_numpy(dtype=np.float64)
    time_of_day_hour = df['time_of_day_hour'].to_numpy(dtype=np.float64)
    day_of_week = df['day_of_week'].to_numpy(dtype=np.float64)
    merchant_risk_score = df['merchant_risk_score'].to_numpy(dtype=np.float64)
    prior_disputes = df['prior_disputes'].to_numpy(dtype=np.float64)
    is_foreign_transaction = df['is_foreign_transaction'].to_numpy(dtype=np.float64)
    is_new_merchant = df['is_new_merchant'].to_numpy(dtype=np.float64)
    used_vpn = df['used_vpn'].to_numpy(dtype=np.float64)
    ip_country_mismatch = df['ip_country_mismatch'].to_numpy(dtype=np.float64)
    billing_shipping_mismatch = df['billing_shipping_mismatch'].to_numpy(dtype=np.float64)
    is_ai_generated_scam_attempt = df['is_ai_generated_scam_attempt'].to_numpy(dtype=np.float64)

    # --- 2. 类别 WoE 编码 ---
    merchant_category_woe = df['merchant_category'].astype(str).map(WOE_MAPS['merchant_category']).fillna(0.0).to_numpy(dtype=np.float64)
    card_type_woe = df['card_type'].astype(str).map(WOE_MAPS['card_type']).fillna(0.0).to_numpy(dtype=np.float64)
    auth_method_woe = df['auth_method'].astype(str).map(WOE_MAPS['auth_method']).fillna(0.0).to_numpy(dtype=np.float64)
    channel_woe = df['channel'].astype(str).map(WOE_MAPS['channel']).fillna(0.0).to_numpy(dtype=np.float64)
    device_type_woe = df['device_type'].astype(str).map(WOE_MAPS['device_type']).fillna(0.0).to_numpy(dtype=np.float64)

    # --- 3. 类别独热指示项 ---
    ohe_merchant_category_0 = (df['merchant_category'].astype(str).to_numpy() == 'Crypto Exchange').astype(np.float64)
    ohe_merchant_category_1 = (df['merchant_category'].astype(str).to_numpy() == 'Electronics').astype(np.float64)
    ohe_merchant_category_2 = (df['merchant_category'].astype(str).to_numpy() == 'Fuel').astype(np.float64)
    ohe_merchant_category_3 = (df['merchant_category'].astype(str).to_numpy() == 'Gaming').astype(np.float64)
    ohe_merchant_category_4 = (df['merchant_category'].astype(str).to_numpy() == 'Gift Cards').astype(np.float64)
    ohe_merchant_category_5 = (df['merchant_category'].astype(str).to_numpy() == 'Groceries').astype(np.float64)
    ohe_merchant_category_6 = (df['merchant_category'].astype(str).to_numpy() == 'Healthcare').astype(np.float64)
    ohe_merchant_category_7 = (df['merchant_category'].astype(str).to_numpy() == 'Online Retail').astype(np.float64)
    ohe_merchant_category_8 = (df['merchant_category'].astype(str).to_numpy() == 'Restaurants').astype(np.float64)
    ohe_merchant_category_9 = (df['merchant_category'].astype(str).to_numpy() == 'Streaming').astype(np.float64)
    ohe_merchant_category_10 = (df['merchant_category'].astype(str).to_numpy() == 'Travel').astype(np.float64)
    ohe_merchant_category_11 = (df['merchant_category'].astype(str).to_numpy() == 'Utilities').astype(np.float64)
    ohe_card_type_0 = (df['card_type'].astype(str).to_numpy() == 'Amex').astype(np.float64)
    ohe_card_type_1 = (df['card_type'].astype(str).to_numpy() == 'Discover').astype(np.float64)
    ohe_card_type_2 = (df['card_type'].astype(str).to_numpy() == 'Mastercard').astype(np.float64)
    ohe_card_type_3 = (df['card_type'].astype(str).to_numpy() == 'RuPay').astype(np.float64)
    ohe_card_type_4 = (df['card_type'].astype(str).to_numpy() == 'Visa').astype(np.float64)
    ohe_auth_method_0 = (df['auth_method'].astype(str).to_numpy() == '3D Secure').astype(np.float64)
    ohe_auth_method_1 = (df['auth_method'].astype(str).to_numpy() == 'Biometric').astype(np.float64)
    ohe_auth_method_2 = (df['auth_method'].astype(str).to_numpy() == 'No Authentication').astype(np.float64)
    ohe_auth_method_3 = (df['auth_method'].astype(str).to_numpy() == 'OTP').astype(np.float64)
    ohe_auth_method_4 = (df['auth_method'].astype(str).to_numpy() == 'PIN').astype(np.float64)
    ohe_channel_0 = (df['channel'].astype(str).to_numpy() == 'ATM').astype(np.float64)
    ohe_channel_1 = (df['channel'].astype(str).to_numpy() == 'Contactless').astype(np.float64)
    ohe_channel_2 = (df['channel'].astype(str).to_numpy() == 'In-App').astype(np.float64)
    ohe_channel_3 = (df['channel'].astype(str).to_numpy() == 'Online').astype(np.float64)
    ohe_channel_4 = (df['channel'].astype(str).to_numpy() == 'POS').astype(np.float64)
    ohe_device_type_0 = (df['device_type'].astype(str).to_numpy() == 'ATM Machine').astype(np.float64)
    ohe_device_type_1 = (df['device_type'].astype(str).to_numpy() == 'Android Phone').astype(np.float64)
    ohe_device_type_2 = (df['device_type'].astype(str).to_numpy() == 'Mac').astype(np.float64)
    ohe_device_type_3 = (df['device_type'].astype(str).to_numpy() == 'POS Terminal').astype(np.float64)
    ohe_device_type_4 = (df['device_type'].astype(str).to_numpy() == 'Smart Watch').astype(np.float64)
    ohe_device_type_5 = (df['device_type'].astype(str).to_numpy() == 'Tablet').astype(np.float64)
    ohe_device_type_6 = (df['device_type'].astype(str).to_numpy() == 'Windows PC').astype(np.float64)
    ohe_device_type_7 = (df['device_type'].astype(str).to_numpy() == 'iPhone').astype(np.float64)

    # --- 4. PySR 发现的 1D 非线性符号公式 (无除法奇点) ---
    pysr1d_p1_velocity_score = 0.0684615657515978*velocity_score + 0.34650007*np.tanh((0.0920557611074486*velocity_score - 1.74303321231647)*(np.maximum(0, -0.0920557611074486*velocity_score + (0.0920557611074486*velocity_score - 1.74303321231647)**2 + 1.74303321231647) + 0.011209681)) - 0.7436967*np.maximum(0, 2.21699497581597 - 0.565608178894536*velocity_score) - 1.33253587497584
    pysr1d_p2_velocity_score = -0.64014417*np.sin(0.0920557611074486*velocity_score - 1.93087406231647)*np.sin(0.665927923760241*velocity_score - 12.6090368941519)*np.sin(np.maximum(0, 0.0920557611074486*velocity_score - 0.31023421231647))*np.tanh(np.sin(0.0920557611074486*velocity_score - 1.94601899231647))
    pysr1d_p1_merchant_risk_score = (0.0417419934197548*merchant_risk_score - 1.47077847768935)*(-0.0133994230735751*merchant_risk_score - np.tanh(np.maximum(0, (5.02393416490969 - 0.0791620552699892*merchant_risk_score)*(0.158324110539978*merchant_risk_score - 3.68278712981939))) + 1.85229835998729) + np.tanh(0.0791620552699892*merchant_risk_score - 2.78927376490969) + 0.22225058
    pysr1d_p2_merchant_risk_score = 0.19512452*np.cos((0.0791620552699892*merchant_risk_score - 6.43584446490969)*(0.0791620552699892*merchant_risk_score + np.tanh(0.109219615287609*merchant_risk_score - 3.84835141654981) - 2.82536986090969))
    pysr1d_p1_customer_age = (np.sqrt(np.abs(0.0558812839513746*customer_age - 2.8743367606281)) - 0.5154292)*(0.0558812839513746*customer_age - np.maximum(0, 0.0558812839513746*customer_age - (0.0639963193017661*customer_age - 2.42393446130341)*(-0.0558812839513746*customer_age + np.sqrt(np.abs(0.0558812839513746*customer_age - 2.8743367606281)) + 2.8743367606281) - 4.4100340606281) - 2.8743367606281) + 0.15889539
    pysr1d_p2_customer_age = 0.29571617*np.sin(0.453776534116372*customer_age - 21.6078381778913)*np.maximum(0, -0.0558812839513746*customer_age + np.sin((0.0558812839513746*customer_age - 2.8743367606281)**3*(0.0558812839513746*customer_age - 2.6770506906281)) + 2.5303443206281)
    pysr1d_p1_hours_since_last_txn = (0.146997469099875 - 0.0271635042928535*np.maximum(0, 0.159099959314264*hours_since_last_txn - 1.46838524303816))*(0.159099959314264*hours_since_last_txn - 1.05493887303816) + 0.38144255*np.tanh(0.636399837257057*hours_since_last_txn - 0.40900409215264) - 0.286356493919617
    pysr1d_p2_hours_since_last_txn = np.cos((0.159099959314264*hours_since_last_txn - 1.05493887303816)**2 + 0.7047163)*np.maximum(0, (0.08759336 - np.maximum(0, 1.51477697303816 - 0.159099959314264*hours_since_last_txn))*np.maximum(0, np.cos(0.159099959314264*hours_since_last_txn - 0.95967695303816)) + 0.019011335)
    pysr1d_p1_txn_count_last_24h = 0.251005004402816*txn_count_last_24h - 1.5300311*np.log(np.abs((0.66694321272781*txn_count_last_24h - 1.99011029544501)*(0.66694321272781*txn_count_last_24h - 0.305713695445006) + 7.9965024) + 1) - 0.37635138886293*np.tanh(0.66694321272781*txn_count_last_24h + np.maximum(0, 0.66694321272781*txn_count_last_24h - 1.99011029544501) - 1.13349509544501) + 3.15584464530062
    pysr1d_p2_txn_count_last_24h = -0.08493531*np.tanh(np.cos(1.33388642545562*txn_count_last_24h - 5.18070109089001)*np.maximum(0, (1.33388642545562*txn_count_last_24h - 4.91106949089001)*(np.cos(0.66694321272781*txn_count_last_24h - 3.55398779544501) + 0.84994525)))
    pysr1d_p1_amount_usd = -np.tanh(1.618985*np.log(np.abs(-9.21742259048675e-5*amount_usd + np.sqrt(np.maximum(0, 0.026413491 - (0.00488749965162148*amount_usd - 0.390330340827086)**2)) + 0.0311733293764587) + 1) - 1.618985*np.sqrt(np.maximum(0, 0.04932549 - (0.00488749965162148*amount_usd - 0.390330340827086)**2)))
    pysr1d_p2_amount_usd = np.tanh(4.5530953*np.sin(0.00488749965162148*amount_usd + 0.250959489172914))*np.maximum(0, 0.05053677 - np.maximum(0, -0.00488749965162148*amount_usd + (-0.00488749965162148*amount_usd + np.sin(np.maximum(0, 0.00488749965162148*amount_usd - 0.390330340827086)) + 0.0181397808270864)*np.sin(0.00488749965162148*amount_usd - 0.390330340827086) + 0.390330340827086))
    pysr1d_p1_account_balance_usd = np.maximum(0, (np.tanh(0.000292999817559044*account_balance_usd + np.sqrt(np.abs(0.000585999635118088*account_balance_usd - 0.31610211022963)) - 0.584843811114815) - 0.9104443)*np.tanh(0.000585999635118088*account_balance_usd - 0.33649953022963)) - 0.012769253
    pysr1d_p1_card_age_months = (0.0257358516493696 - 0.06201367*np.maximum(0, 0.179284609133392*card_age_months - 8.40087321688671))*np.tanh(1.96628530507113*card_age_months - 116.693581674325)*np.tanh((0.179284609133392*card_age_months - 8.40087321688671)*(0.179284609133392*card_age_months - 7.96762916688671) - 1.8080133) + 0.049997132
    pysr1d_p1_distance_from_home_km = (0.0212482059792219*distance_from_home_km - 0.288837815523187)*np.sqrt(np.maximum(0, -0.0269212383140557*distance_from_home_km + np.tanh((0.0860593889049669*distance_from_home_km - 3.74619892969948)*(0.0860593889049669*distance_from_home_km - 1.16984962969948)*np.maximum(0, 0.0860593889049669*distance_from_home_km - 1.16984962969948) - 0.34314957) + 0.365954268017489))

    # --- 5. PySR 发现的 22 个纯净 2D 交互符号公式 (无除法奇点) ---
    pysr2d_customer_age__x__merchant_risk_score = (0.545415517994579 - 0.0106036703318928*customer_age)*(0.0135520783893372*merchant_risk_score - 0.752646267622802)*(0.0791620552699892*merchant_risk_score - (0.0558812839513746*customer_age - 2.8743367606281)*(-0.0210817463604793*customer_age + np.maximum(0, 0.0370970015026776*merchant_risk_score - 1.30711226098575) + 1.08437090663291) - 2.78927376490969)
    pysr2d_merchant_risk_score__x__velocity_score = (0.0920557611074486*velocity_score - 2.02365541231647)*(-0.17895773*np.tanh(0.0791620552699892*merchant_risk_score - 2.78927376490969) + 0.18239175*np.tanh(0.158324110539978*merchant_risk_score - 5.57854752981939) - 0.016932078*np.tanh(0.0791620552699892*merchant_risk_score + 0.0920557611074486*velocity_score - 4.53230697722617))
    pysr2d_customer_age__x__velocity_score = (0.0920557611074486*velocity_score - 1.74303321231647)*(0.0558812839513746*customer_age - 0.0456827975659641*velocity_score - 2.00935414106055)*np.maximum(0, -0.00187051510585396*customer_age - 0.00274253839888695*velocity_score + 0.176131666493664)
    pysr2d_auth_method_woe__x__velocity_score = -np.tanh((0.00140056525499771*velocity_score - 0.0871120303632744)*(0.0920557611074486*velocity_score - 1.74303321231647)*(1.51099241270448*auth_method_woe - 0.059791528*(1.51099241270448*auth_method_woe + 0.394788101483295)**2*(1.51099241270448*auth_method_woe + 0.0920557611074486*velocity_score - 1.34824511083318) + 0.345224001483295))
    pysr2d_ip_country_mismatch__x__is_foreign_transaction = -0.16131637*np.tanh((7.96554980723616*ip_country_mismatch - 0.272886745200835)*(7.67199726811614*is_foreign_transaction - 0.13263723204296)) - 0.00254763265127764*np.tanh(7.67199726811614*is_foreign_transaction - 0.29395360204296) + 0.00254763265127764*np.maximum(0, 7.67199726811614*is_foreign_transaction - 0.13263723204296) + 4.02341816013833e-5
    pysr2d_merchant_category_woe__x__merchant_risk_score = np.log(np.maximum(0, 0.0791620552699892*merchant_risk_score - (2.10542267457759*merchant_category_woe + 0.303604085348106)*np.maximum(0, 2.10542267457759*merchant_category_woe + 0.428555835348106) + np.maximum(0, 2.22684787431943*merchant_category_woe + 0.453271764617803) - 4.52852916490969) + 1) - 0.0034357195
    pysr2d_auth_method_woe__x__merchant_risk_score = (0.0896007621588385*auth_method_woe + 0.0234106501705263)*(0.0122310015742631*auth_method_woe - (0.1651696328374*auth_method_woe + 0.043155084845104)*(0.0791620552699892*merchant_risk_score - 2.78927376490969) - np.tanh(0.202820360458081*auth_method_woe - 0.0791620552699892*merchant_risk_score + 2.84226613229299) + 0.0031956837441029)
    pysr2d_is_new_merchant__x__merchant_risk_score = (0.031492432663972*is_new_merchant - 0.00480343282800061)*(-1.63544316643966*is_new_merchant - 0.0930932787398009*merchant_risk_score + 8.07520274487073)*np.tanh(0.25632125695*merchant_risk_score - 8.95941373858606)
    pysr2d_auth_method_woe__x__billing_shipping_mismatch = (8.87008987313633*billing_shipping_mismatch - 0.462896253341393)*((-1.51099241270448*auth_method_woe - 0.394788101483295)*(0.00961033180069121*auth_method_woe + 0.0007020609*(1.51099241270448*auth_method_woe + 0.394788101483295)**2 + 0.00251096207652597) + 0.0134844985)
    pysr2d_cvv_retry_count__x__merchant_risk_score = (0.051429907794056 - 0.0149643775*(0.0791620552699892*merchant_risk_score - 3.19563871490969)**2)*np.tanh((3.45475917023961*cvv_retry_count - 0.29512115854551)*(np.maximum(0, 0.0791620552699892*merchant_risk_score - 2.78927376490969) - 0.45756575)*np.log(3.4368224*np.abs(0.0791620552699892*merchant_risk_score - 2.78927376490969) + 1))
    pysr2d_is_new_merchant__x__velocity_score = -0.017744392*np.tanh((2.78140471761623*is_new_merchant - 0.424238129556692)**2*(0.0920557611074486*velocity_score - 1.74303321231647)) + np.tanh((0.0930117202181097*is_new_merchant - 0.0141867589287758)*(0.0920557611074486*velocity_score - 1.74303321231647)*np.log(np.abs(0.0920557611074486*velocity_score - 3.92844041231647) + 1))
    pysr2d_amount_usd__x__merchant_risk_score = np.tanh((5.54695888981939 - 0.158324110539978*merchant_risk_score)*(0.00488749965162148*amount_usd - 0.390330340827086)*np.maximum(0, (2.59893071490969 - 0.0791620552699892*merchant_risk_score)*(0.00488749965162148*amount_usd - 0.049869410827086)*(0.0791620552699892*merchant_risk_score - 2.78927376490969)))
    pysr2d_customer_age__x__is_new_merchant = (0.0911577526523449*is_new_merchant - 0.0133000433307983*np.tanh((0.0558812839513746*customer_age - 2.8743367606281)*(-0.0558812839513746*customer_age - np.maximum(0, 2.78140471761623*is_new_merchant - 0.424238129556692) + 4.3642210606281)) - 0.0266804311199448)*np.tanh(0.0558812839513746*customer_age - 3.2801475906281)
    pysr2d_cvv_retry_count__x__velocity_score = (0.058970183*np.tanh(3.45475917023961*cvv_retry_count - 0.29512115854551) + 0.00805900791662286)*(0.0920557611074486*velocity_score - np.maximum(0, (0.559516488748724*cvv_retry_count - 0.0477964298661625)*(0.0920557611074486*velocity_score - 1.74303321231647) + 0.061068907*np.tanh(0.0920557611074486*velocity_score - 1.74303321231647) + 0.16434267) - 1.74303321231647)
    pysr2d_is_foreign_transaction__x__merchant_risk_score = (7.67199726811614*is_foreign_transaction - 0.29169681204296)*(0.017404579*np.tanh(0.316648221079957*merchant_risk_score - 10.7145405296388) - 0.009518181354362) - 0.00182063348552982
    pysr2d_customer_age__x__hours_since_last_txn = (0.000666730104505233*customer_age - 0.0342942522663649)*(0.159099959314264*hours_since_last_txn - 0.65327369303816)*(-np.tanh(0.159099959314264*hours_since_last_txn - 1.05493887303816) + np.maximum(0, 2.408158 - np.tanh(0.111762567902749*customer_age + 0.159099959314264*hours_since_last_txn - 5.03461089429435)))
    pysr2d_customer_age__x__used_vpn = (5.53867872984035*used_vpn - 0.186852069913663)*((0.0902519696557581 - 0.00119031433737787*customer_age)*np.tanh((0.0558812839513746*customer_age - 2.8743367606281)*((0.0558812839513746*customer_age - 2.8743367606281)**2 - 0.3662942)) + 0.005362598)
    pysr2d_txn_count_last_24h__x__velocity_score = (2.94332594544501 - 0.66694321272781*txn_count_last_24h)*(0.0920557611074486*velocity_score - 1.74303321231647)*(0.00571503372209175*txn_count_last_24h - 0.0011195776558565*velocity_score + 0.00414543735833848)*np.tanh((0.66694321272781*txn_count_last_24h - 1.27110999544501)*(0.0920557611074486*velocity_score - 1.74303321231647))
    pysr2d_time_of_day_hour__x__velocity_score = (0.112032395191179*velocity_score - 0.117465414805221)*np.tanh(0.145588825128311*time_of_day_hour + (0.0794815043626316 - 0.145588825128311*time_of_day_hour)*(0.0920557611074486*velocity_score - 1.74303321231647) - 0.0794815043626316)*np.maximum(0, 0.573859712316474 - 0.0920557611074486*velocity_score)
    pysr2d_auth_method_woe__x__customer_age = (0.00146966184175523*customer_age - 0.110129444618542)*np.tanh((2.2305101006281 - 0.0558812839513746*customer_age)*(1.51099241270448*auth_method_woe + 0.394788101483295))
    pysr2d_merchant_risk_score__x__used_vpn = (0.115091530425766*used_vpn - 0.00388271133577839)*(np.tanh(0.151275251987751*merchant_risk_score - 5.29406761026103) - np.tanh(np.log(np.abs(0.151275251987751*merchant_risk_score - 5.26116977908693) + 1)) + 0.26491985)
    pysr2d_ip_country_mismatch__x__merchant_risk_score = (7.96554980723616*ip_country_mismatch - 0.622997405200835)*((0.0171698105965548 - 0.000608471102884162*merchant_risk_score)*np.tanh(0.316648221079957*merchant_risk_score - 11.5190638796388) + 0.0093042655)

    # --- 6. 闭式对数几率线性组合 + Logistic Sigmoid ---
    logit = np.full(len(df), -8.269336825734, dtype=np.float64)
    logit += (+1.872348293151e-04) * amount_usd
    logit += (-3.411877007863e-03) * hours_since_last_txn
    logit += (+3.541763669822e-02) * txn_count_last_24h
    logit += (+7.870872236287e-05) * distance_from_home_km
    logit += (+7.669772696598e-04) * card_age_months
    logit += (-7.284944191408e-04) * customer_age
    logit += (-5.103135256968e-06) * account_balance_usd
    logit += (+2.277693434444e+00) * cvv_retry_count
    logit += (+5.074895584088e-02) * velocity_score
    logit += (-1.861040687024e-03) * time_of_day_hour
    logit += (+1.065997951110e-02) * day_of_week
    logit += (-3.097586868969e-03) * merchant_risk_score
    logit += (+4.095110083034e-01) * prior_disputes
    logit += (+1.486523842195e+00) * is_foreign_transaction
    logit += (+1.528319424800e+00) * is_new_merchant
    logit += (+1.625936861511e+00) * used_vpn
    logit += (+2.177092907915e+00) * ip_country_mismatch
    logit += (+2.579420014851e+00) * billing_shipping_mismatch
    logit += (+2.775082269812e+00) * is_ai_generated_scam_attempt
    logit += (-4.671550833830e-02) * merchant_category_woe
    logit += (-1.997484521804e+00) * card_type_woe
    logit += (+4.486248907027e-01) * auth_method_woe
    logit += (-4.178649935859e+00) * channel_woe
    logit += (-4.821017346642e+00) * device_type_woe
    logit += (-3.416836264020e-01) * ohe_merchant_category_0
    logit += (-1.862724070866e-01) * ohe_merchant_category_1
    logit += (+5.968448173700e-02) * ohe_merchant_category_2
    logit += (+3.453305761187e-01) * ohe_merchant_category_3
    logit += (+2.541411580980e-01) * ohe_merchant_category_4
    logit += (-2.072521758755e-01) * ohe_merchant_category_5
    logit += (-5.474288549225e-02) * ohe_merchant_category_6
    logit += (-9.816164033741e-02) * ohe_merchant_category_7
    logit += (-5.924807670780e-02) * ohe_merchant_category_8
    logit += (+6.716423168811e-01) * ohe_merchant_category_9
    logit += (+2.007607723380e-01) * ohe_merchant_category_10
    logit += (+9.998370869563e-02) * ohe_merchant_category_11
    logit += (+4.294988335166e-01) * ohe_card_type_0
    logit += (-4.575298698348e-01) * ohe_card_type_1
    logit += (-1.108186076634e-01) * ohe_card_type_2
    logit += (+3.768796568481e-03) * ohe_card_type_3
    logit += (+4.078683665356e-02) * ohe_card_type_4
    logit += (+2.027978097164e-02) * ohe_auth_method_0
    logit += (-4.636896063938e-01) * ohe_auth_method_1
    logit += (+9.710962921668e-01) * ohe_auth_method_2
    logit += (+2.591350370060e-02) * ohe_auth_method_3
    logit += (-2.301469492535e-01) * ohe_auth_method_4
    logit += (-7.944486046708e-02) * ohe_channel_0
    logit += (-2.493644781903e-01) * ohe_channel_1
    logit += (-1.035814078474e-01) * ohe_channel_2
    logit += (+9.280801624527e-02) * ohe_channel_3
    logit += (+1.155590467409e-01) * ohe_channel_4
    logit += (+1.710729899154e-01) * ohe_device_type_0
    logit += (-2.517194229213e-01) * ohe_device_type_1
    logit += (+1.188597506151e-01) * ohe_device_type_2
    logit += (+2.013621221528e-01) * ohe_device_type_3
    logit += (+1.271560021722e-01) * ohe_device_type_4
    logit += (+9.994324590058e-02) * ohe_device_type_5
    logit += (-2.308878694595e-01) * ohe_device_type_6
    logit += (+1.932673070801e-01) * ohe_device_type_7
    logit += (+4.866034865413e-01) * pysr1d_p1_velocity_score
    logit += (+1.226485184723e+00) * pysr1d_p2_velocity_score
    logit += (+1.009574712799e+00) * pysr1d_p1_merchant_risk_score
    logit += (+6.254736971153e-01) * pysr1d_p2_merchant_risk_score
    logit += (+8.986309290177e-01) * pysr1d_p1_customer_age
    logit += (+1.716988758275e+00) * pysr1d_p2_customer_age
    logit += (+1.245912994470e+00) * pysr1d_p1_hours_since_last_txn
    logit += (+2.579887373357e+00) * pysr1d_p2_hours_since_last_txn
    logit += (+2.221804443234e+00) * pysr1d_p1_txn_count_last_24h
    logit += (+1.315685017947e+00) * pysr1d_p2_txn_count_last_24h
    logit += (+1.258164241834e+00) * pysr1d_p1_amount_usd
    logit += (+3.946448911734e+00) * pysr1d_p2_amount_usd
    logit += (+1.390987063373e+00) * pysr1d_p1_account_balance_usd
    logit += (+1.068183146480e+00) * pysr1d_p1_card_age_months
    logit += (+1.643311589747e+00) * pysr1d_p1_distance_from_home_km
    logit += (+7.983943371390e-01) * pysr2d_customer_age__x__merchant_risk_score
    logit += (+1.173050844921e+00) * pysr2d_merchant_risk_score__x__velocity_score
    logit += (+2.296102495234e+00) * pysr2d_customer_age__x__velocity_score
    logit += (+6.053318474378e-01) * pysr2d_auth_method_woe__x__velocity_score
    logit += (+1.775187038634e+00) * pysr2d_ip_country_mismatch__x__is_foreign_transaction
    logit += (+3.830012082003e+00) * pysr2d_merchant_category_woe__x__merchant_risk_score
    logit += (+6.591381043609e-01) * pysr2d_auth_method_woe__x__merchant_risk_score
    logit += (+6.152851033761e-01) * pysr2d_is_new_merchant__x__merchant_risk_score
    logit += (+5.787729928026e-01) * pysr2d_auth_method_woe__x__billing_shipping_mismatch
    logit += (-8.395897921373e-02) * pysr2d_cvv_retry_count__x__merchant_risk_score
    logit += (+6.521177213458e-02) * pysr2d_is_new_merchant__x__velocity_score
    logit += (+1.297345815325e+00) * pysr2d_amount_usd__x__merchant_risk_score
    logit += (+8.155293705648e-01) * pysr2d_customer_age__x__is_new_merchant
    logit += (+1.342652254932e+00) * pysr2d_cvv_retry_count__x__velocity_score
    logit += (+5.892055318742e-01) * pysr2d_is_foreign_transaction__x__merchant_risk_score
    logit += (+1.766252355708e+00) * pysr2d_customer_age__x__hours_since_last_txn
    logit += (+1.389932629225e+00) * pysr2d_customer_age__x__used_vpn
    logit += (+1.874478628867e+00) * pysr2d_txn_count_last_24h__x__velocity_score
    logit += (+7.162256426684e+00) * pysr2d_time_of_day_hour__x__velocity_score
    logit += (+1.294766958215e+00) * pysr2d_auth_method_woe__x__customer_age
    logit += (-4.857271602834e-01) * pysr2d_merchant_risk_score__x__used_vpn
    logit += (+3.199022823892e-01) * pysr2d_ip_country_mismatch__x__merchant_risk_score
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))


if __name__ == "__main__":
    in_path = sys.argv[1] if len(sys.argv) > 1 else "data/test.csv"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "submission_symbolic.csv"
    t0 = time.time()
    df_in = pd.read_csv(in_path)
    probs = predict_fraud_proba(df_in)
    pd.DataFrame({"id": df_in["id"].to_numpy(), "is_fraud": probs}).to_csv(out_path, index=False)
    print(f"Done: {len(probs):,} rows in {time.time()-t0:.2f}s -> {out_path} (mean={probs.mean():.6f})")
