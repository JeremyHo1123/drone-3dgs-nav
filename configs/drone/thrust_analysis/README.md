# EA4014 推力分析（2026-09-21）

`configs/drone/airframe.md` 裡推重比、p 指數、1355 槳交叉檢查的計算依據。

| 檔案 | 內容 |
|---|---|
| `ea4014_tables.py` | 廠商 6S 推力表 7 張（KV370 × 4、KV400 × 3）逐欄抄錄；已用「力效 = 拉力/功率」「功率 = V×I」檢查，91 列都在 1% 內 |
| `motor_model2.py` | 馬達模型 ω = Kv(dV − IR)、I = I0 + Kv·kQ·ω² 的擬合、16→15 吋驗證、13 吋預測 |
| `prop1355.py` | KV370 + 1355 的 p 指數與「3.15 kg 懸停油門」預測，對照實測 0.64–0.68 |

執行（任一有 numpy 的 Python）：`cd configs/drone/thrust_analysis && python prop1355.py`
