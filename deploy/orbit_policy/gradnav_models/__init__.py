"""grad_nav 的模型原始碼（上游 Qianzhong-Chen/grad_nav @ 95218ab），部署用的副本。

actor_vla_moe.py、moe.py、model_utils.py、vae.py 與上游逐字相同，只把 actor_vla_moe.py 的兩行
`from models import ...` 改成相對匯入（這樣不需要整個 grad_nav repo）。
squeeze_net_nodl.py 是本專案寫的：與上游 models/squeeze_net.py 結構、參數名稱完全相同，
但不依賴 torchvision、不下載 ImageNet 權重（權重一律從部署包載入）。
"""
