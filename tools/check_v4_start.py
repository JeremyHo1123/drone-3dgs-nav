#!/usr/bin/env python3
"""
v4 檢查（2026-10-29，pro 6000）：回合重設時，環境是否照 ORBIT_START_MODE 和機上 orbit_runtime.py 的 reset() 一樣重新開始，
高度積分器是否歸零。不訓練、不用 policy（動作用固定的懸停附近值）。

建立 4 架的 DroneVLAOrbitEnv（起點不擾動、標稱機體），先飛 --pre 步，再把第 1 架的步數設到回合最後一步，
讓它在下一步被環境重設，檢查：
  1. 這一步回傳的歷史（下一步給 VAE 的輸入）：第 1 架 deploy = 全 0、deploy_warm = 5 份重設後的觀測；其他架照常
  2. 第 1 架的 actions、prev_actions = 標稱懸停指令 [0, 0, 0, f_hover_prog]
  3. 第 1 架的積分器 f_I = 0，其他架不是 0
  4. 再走一步：第 1 架的歷史 = [前 4 格同上, 重設後的觀測]
用法：cd ~/drone && ~/anaconda3/envs/droneenv/bin/python tools/check_v4_start.py --cfg <v4 設定檔> [--mode deploy|deploy_warm]
"""
import argparse
import os
import sys

import torch
import yaml

GN = os.path.expanduser("~/drone/repos/grad_nav")
ap = argparse.ArgumentParser()
ap.add_argument("--cfg", required=True, help="v4 設定檔（相對於 repos/grad_nav）")
ap.add_argument("--mode", default=None, help="蓋掉設定檔的 ORBIT_START_MODE")
ap.add_argument("--pre", type=int, default=30)
a = ap.parse_args()
sys.path.insert(0, GN)
os.chdir(GN)
import envs  # noqa: E402

cfg = yaml.safe_load(open(a.cfg))
eh = dict(cfg["params"]["env_hyper"])
if a.mode:
    eh["ORBIT_START_MODE"] = a.mode
mode = eh.get("ORBIT_START_MODE", "upstream")
assert mode in ("deploy", "deploy_warm"), f"這個檢查只用在 deploy / deploy_warm，收到 {mode}"
assert eh.get("HEIGHT_INTEGRATOR", {}).get("enabled", False) is True, "設定檔沒有開高度積分器"
N, dev = 4, "cuda:0"
env = envs.DroneVLAOrbitEnv(render=False, device=dev, num_envs=N, seed=0, episode_length=700, no_grad=True,
                            stochastic_init=False, MM_caching_frequency=cfg["params"]["diff_env"]["MM_caching_frequency"],
                            map_name=cfg["params"]["config"]["map_name"], eval_task_id=0, env_hyper=eh)
env.domain_randomization = False      # 標稱機體：固定動作下不會有架太重而提前掉下（會打亂「只有第 1 架結束」）
ok, fail = 0, 0


def check(name, cond, info=""):
    global ok, fail
    ok += bool(cond)
    fail += not bool(cond)
    print(f"  {'通過' if cond else '失敗'}  {name} {info}")


with torch.no_grad():
    env.reset()
    start = env.start_cmd_deploy
    check("起始指令 = 標稱懸停（全部重設時）", torch.allclose(env.actions, start.expand(N, 4)) and torch.allclose(env.prev_actions, start.expand(N, 4)),
          f"{env.actions[:, 3].tolist()}")
    act = torch.zeros(N, 4, device=dev)
    act[:, 3] = float(start[3]) / 0.25 - 1.0 + 0.02            # 稍微高於懸停，讓高度與積分器有變化
    zl = torch.zeros(N, env.num_latent, device=dev)
    for _ in range(a.pre):
        obs, priv, hist, _, rew, done, vlm, _ = env.step(act, zl)
    fI_before = env.height_integrator.f_I.clone()
    check(f"飛 {a.pre} 步後積分器不是 0", bool((fI_before.abs() > 0).all()), f"{fI_before.tolist()}")
    hist_prev = hist.clone()
    env.progress_buf[1] = env.episode_length - 1                # 第 1 架下一步回合結束 → step() 裡被重設
    obs, priv, hist, _, rew, done, vlm, _ = env.step(act, zl)
    check("只有第 1 架結束", done.tolist() == [0, 1, 0, 0], f"{done.tolist()}")
    D = env.num_obs
    h = hist.view(N, env.num_history, D)
    if mode == "deploy":
        check("第 1 架回傳的歷史 = 全 0", bool((h[1] == 0).all()))
    else:
        check("第 1 架回傳的歷史 = 5 份重設後的觀測", bool(torch.allclose(h[1], env.vae_obs_buf[1].expand(env.num_history, D))))
    hp = hist_prev.view(N, env.num_history, D)
    check("其他架的歷史照常往前推一格", bool(torch.equal(h[[0, 2, 3], :-1], hp[[0, 2, 3], 1:])))
    check("第 1 架 actions、prev_actions = 標稱懸停",
          bool(torch.allclose(env.actions[1], start) and torch.allclose(env.prev_actions[1], start) and torch.allclose(env.prev_prev_actions[1], start)))
    fI = env.height_integrator.f_I
    check("第 1 架 f_I = 0、其他架不是 0", float(fI[1]) == 0.0 and bool((fI[[0, 2, 3]].abs() > 0).all()), f"{fI.tolist()}")
    obs1 = env.vae_obs_buf[1].clone()
    obs, priv, hist, _, rew, done, vlm, _ = env.step(act, zl)
    h = hist.view(N, env.num_history, D)
    first4 = torch.zeros(env.num_history - 1, D, device=dev) if mode == "deploy" else obs1.expand(env.num_history - 1, D)
    check("再一步：第 1 架歷史 = [前 4 格同上, 重設後的觀測]", bool(torch.allclose(h[1, :-1], first4) and torch.allclose(h[1, -1], obs1)))
print(f"\n結果（{mode}）：{ok} 通過、{fail} 失敗")
sys.exit(1 if fail else 0)
