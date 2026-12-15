# SousVide／FiGS 的本專案修改

`repos/` 不在本 repo 追蹤範圍內，所以 `repos/SousVide` 裡的修改匯出成 patch 保存（做法同 `configs/grad_nav/README.md`）。

## `hierarchical_localization.patch`

- 改的檔：`repos/SousVide/FiGS/Hierarchical-Localization/hloc/reconstruction.py`（FiGS 的子模組 hloc）
- 基準版本：hloc commit `e334220`（`e33422019fee354b7887d05cf6deb525cfe47524`）
- 內容：`run_reconstruction` 改成掃描磁碟上的模型目錄、用 `pycolmap.Reconstruction(d).num_reg_images()` 取註冊影像最多的模型，程式裡的註解標記是 `PATCH(drone-3dgs-nav)`（`notes/05-06-capture-and-gsplat.md` 簡寫成 `PATCH(drone)`）。原因：pycolmap 0.6.1 回傳的字典 key 和磁碟上的資料夾編號對不起來，`transforms.json` 只剩 2 個 frame。細節見 `notes/05-06-capture-and-gsplat.md` 第 3 節
- 2026-11-19 從 pro 6000 匯出並驗證：在乾淨的基準版本上套用後，和 pro 6000 的檔案逐位元組相同
- 還原：`cd repos/SousVide/FiGS/Hierarchical-Localization && git apply /path/to/drone/configs/sousvide/hierarchical_localization.patch`
- pro 6000 上的 `hloc/reconstruction.py.orig` 是當初用 `patch` 指令留下的原始檔，不另外保存

重新匯出：

```bash
git -C repos/SousVide/FiGS/Hierarchical-Localization diff --binary -- hloc/reconstruction.py > configs/sousvide/hierarchical_localization.patch
```

## 相機設定

`repos/SousVide/configs/{camera,captures}/` 的 iPhone 12 設定和本專案 `configs/` 的同名檔相同。只有 `configs/camera/iphone12_colmap.json`（OPENCV 模型、1080×1920，2026-09-01 產生，目前沒有程式用到）原本只在 SousVide 裡，2026-11-19 複製一份到本專案的 `configs/camera/`。
