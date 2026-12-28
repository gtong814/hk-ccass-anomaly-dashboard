# hk-ccass-anomaly-dashboard

港股 CCASS 異動評分監察 Dashboard（0–100 分）。

## 評分權重
- **CCASS 持股與集中度 (40%)**：首五大集中度變化 + 單一券商最大淨變動
- **成交額異動 (25%)**：當日成交額相對過去 20 日中位數倍數
- **股價波動偏離 (20%)**：當日漲跌幅 Z-score（相對 20 日標準差）
- **企業行動 / 公告 (15%)**：供股、配售、回購、合股/拆股等催化劑
- **申報沽空持倉 (0%)**：獨立提示欄，不計入總分

## 部署步驟
1. 建立新 repo `hk-ccass-anomaly-dashboard` 並上載上述檔案。
2. 在 **Settings → Pages** 將 Source 設為 `Deploy from a branch` (`main` / `/ (root)`)。
3. 在 **Actions** 手動觸發一次 `Update HK CCASS Anomaly Scores` 生成 `data/anomaly_scores.json`。
