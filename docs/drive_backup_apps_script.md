# Stage 7 配套：Google Apps Script 专用文件夹自动备份指南

[简体中文](drive_backup_apps_script.md) | [English](en/drive_backup_apps_script.md)

本方案通过一个绑定到单文件夹的 Google Apps Script Web App，让云端量化节点**免 OAuth、免装 rclone**，每日收盘后自动将 `~/quant/data/live_collection/` 下的模拟盘信号、自动标注结果、交易日志和 Alpaca 模拟盘成交记录同步至 Google Drive：

- **目标文件夹**：`MyDrive/quant_sft/quant_live_backup/`
- **Folder ID**：`<YOUR_BACKUP_FOLDER_ID>`
- **覆盖策略**：同名文件原地更新（不产生重复副本），按 SHA-256 增量上传。

---

## 第一步：部署 Apps Script（浏览器操作，约 2 分钟）

1. 打开 [https://script.google.com](https://script.google.com)（使用你的 Google 账号登录），点击左上角 **新建项目（New project）**，可命名为 `quant_live_backup_webhook`。
2. 清空编辑器里默认内容，粘贴下方完整代码，并把 `SECRET_TOKEN` 改成你自己设置的一串随机密码（例如 `quant_bak_2026_xxxx`）：

```javascript
const TARGET_FOLDER_ID = "REPLACE_WITH_YOUR_DRIVE_FOLDER_ID";
const SECRET_TOKEN = "REPLACE_WITH_YOUR_RANDOM_SECRET";

function doPost(e) {
  try {
    if (!e || !e.postData || !e.postData.contents) {
      return jsonResp({ ok: false, error: "empty body" });
    }
    const payload = JSON.parse(e.postData.contents);
    if (!payload.token || payload.token !== SECRET_TOKEN) {
      return jsonResp({ ok: false, error: "unauthorized" });
    }

    const filename = String(payload.filename || "").replace(/[\\/]/g, "").trim();
    if (!filename) {
      return jsonResp({ ok: false, error: "missing filename" });
    }

    let blob;
    if (payload.encoding === "gzip+base64" && payload.content_b64_gz) {
      const gzBytes = Utilities.base64Decode(payload.content_b64_gz);
      const gzBlob = Utilities.newBlob(gzBytes, "application/x-gzip", filename + ".gz");
      const rawBlob = Utilities.ungzip(gzBlob);
      blob = rawBlob.setName(filename).setContentType(payload.mime_type || "text/plain");
    } else if (typeof payload.content === "string") {
      blob = Utilities.newBlob(payload.content, payload.mime_type || "text/plain", filename);
    } else {
      return jsonResp({ ok: false, error: "missing content" });
    }

    const folder = DriveApp.getFolderById(TARGET_FOLDER_ID);
    const existing = folder.getFilesByName(filename);
    let file;
    let action;

    if (existing.hasNext()) {
      file = existing.next();
      file.setContent(blob.getDataAsString("UTF-8"));
      action = "updated";
    } else {
      file = folder.createFile(blob);
      action = "created";
    }

    return jsonResp({
      ok: true,
      action: action,
      filename: filename,
      file_id: file.getId(),
      bytes: file.getSize(),
    });
  } catch (err) {
    return jsonResp({ ok: false, error: String(err) });
  }
}

function doGet() {
  return jsonResp({ ok: true, service: "quant_live_backup_webhook" });
}

function jsonResp(obj) {
  return ContentService
    .createTextOutput(JSON.stringify(obj))
    .setMimeType(ContentService.MimeType.JSON);
}
```

3. 点击顶部 **保存**，然后点击右上角 **部署（Deploy） → 新建部署（New deployment）**：
   - 类型选择：**Web 应用（Web app）**
   - 执行身份（Execute as）：**我（Me）**
   - 谁可以访问（Who has access）：**任何人（Anyone）**（安全靠 `SECRET_TOKEN` 校验）
4. 点 **部署** → 首次会弹出授权提示，点 **授予访问权限** → 选择你的账号 → 若出现“Google 尚未验证此应用”，点左下角 **高级（Advanced） → 转至 quant_live_backup_webhook（不安全） → 允许**。
5. 复制生成的 **Web 应用网址**（形如 `https://script.google.com/macros/s/AKfycb.../exec`）。

---

## 第二步：更新 GCP 代码并写入 `.env`

1. 把最新的 `config.py` 和 `scripts/sync_live_to_drive.py` 打包上传到 GCP 并解压到 `~/quant`。
2. 在 GCP 终端把 Web App URL 和密码追加到 `~/quant/.env`：

```bash
cat >> ~/quant/.env <<'EOF'
DRIVE_BACKUP_WEBHOOK_URL=https://script.google.com/macros/s/你的ID/exec
DRIVE_BACKUP_TOKEN=你刚刚设置的SECRET_TOKEN
EOF
```

3. 手动测试一次同步：

```bash
cd ~/quant
.venv/bin/python scripts/sync_live_to_drive.py
```

看到 `[ok] ... -> created` 后，打开 Drive 的 `quant_sft/quant_live_backup/` 即可看到文件。

---

## 第三步：添加每日收盘后自动同步（Cron）

GCP 服务器每天 `09:20 SGT`（`01:20 UTC`）关机，把同步任务定在 `09:05 SGT`（美东周一至周五收盘后 = `01:05 UTC`，周二至周六）：

```bash
(crontab -l 2>/dev/null; echo "5 1 * * 2-6 /home/<USER>/quant/.venv/bin/python /home/<USER>/quant/scripts/sync_live_to_drive.py >> /home/<USER>/quant/drive_sync.log 2>&1") | crontab -
crontab -l
```
