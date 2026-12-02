# Informe Cuantitativo de Posicionamiento USD/CLP (v5.0)

**Fecha de Ejecución:** `2026-12-02 08:32:13 CLT`  
**Fecha de Datos:** `2026-12-02`

---

## 🎯 Señal de Mercado

| Métrica | Valor |
| :--- | :--- |
| **Señal de Trading** | **`SELL_USD`** |
| **Probabilidad Estimada Alza USD** | **`42.8%`** |
| **Régimen de Mercado (HMM)** | `SYSTEMIC_STRESS` |
| **Precio Actual USD/CLP** | **$1,024.61 CLP** |
| **Stop-Loss Dinámico (2.0x ATR)** | **$1,058.56 CLP** |
| **Take-Profit Sugerido (3.5x ATR)** | **$965.20 CLP** |
| **Nivel de VIX** | `19.7` |

---

## 📈 Rendimiento Histórico de Simulación (Walk-Forward OOS)

| Métrica de Desempeño | Valor |
| :--- | :--- |
| **Precisión Direccional Promedio** | **`49.3%`** |
| **Rango de DA (Mín / Máx)** | `[23.8%, 78.6%]` |
| **Retorno Acumulado Simulado** | **`-6.85%`** |
| **Retorno Anualizado (CAGR)** | **`-6.36%`** |
| **Sharpe Ratio** | **`-0.511`** |
| **Sortino Ratio** | **`-1.272`** |
| **Profit Factor** | **`0.79`** |
| **Win Rate en Operaciones** | **`40.0%`** (30 trades) |
| **Máximo Drawdown** | **`-11.65%`** |

---

## 🔍 Factores de Mayor Impacto (Explicabilidad SHAP)

```
return_21d                          : +0.719802
terms_of_trade_proxy                : +0.366520
return_10d                          : +0.353940
vol_ratio_21_63                     : +0.294275
realized_vol_63                     : +0.234783
tot_return_21d                      : +0.221075
us_10y2y                            : +0.220446
copper                              : +0.216486
vix                                 : +0.183577
cny_usdclp_corr_21d                 : +0.167146
```

---
*Generado automáticamente por el Pipeline Predictor USD/CLP v5.0 Enterprise.*
