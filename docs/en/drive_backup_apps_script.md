# Stage 7 Companion: Google Apps Script Dedicated Folder Auto-Backup Guide

[简体中文](../drive_backup_apps_script.md) | [English](drive_backup_apps_script.md)

This guide sets up a single-folder-bound Google Apps Script Web App so that your cloud quant node can incrementally sync paper-trading signals, auto-labeled outcomes, trade logs, and Alpaca paper fills from `~/quant/data/live_collection/` to Google Drive after each daily close—**with zero OAuth configuration and no `rclone` installation required**:

- **Target Folder**: `MyDrive/quant_sft/quant_live_backup/`
- **Folder ID**: `<YOUR_BACKUP_FOLDER_ID>`
- **Overwrite Policy**: Updates same-name files in place (no duplicate copies), uploading incrementally via SHA-256 checksums.

---

## Step 1: Deploy the Apps Script Web App (~2 minutes in browser)

1. Open [https://script.google.com](https://script.google.com) (signed in with your Google account), click **New project**, and name it `quant_live_backup_webhook`.
2. Replace the default editor contents with the full script below, updating `TARGET_FOLDER_ID` and setting `SECRET_TOKEN` to a strong random secret (e.g., `quant_bak_2026_xxxx`):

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

3. Click **Save**, then click **Deploy → New deployment**:
   - Type: **Web app**
   - Execute as: **Me**
   - Who has access: **Anyone** (access is authenticated via `SECRET_TOKEN`)
4. Click **Deploy** → authorize access when prompted → select your account → if "Google hasn't verified this app" appears, click **Advanced → Go to quant_live_backup_webhook (unsafe) → Allow**.
5. Copy the generated **Web app URL** (e.g., `https://script.google.com/macros/s/AKfycb.../exec`).

---

## Step 2: Update the Cloud VM & Configure `.env`

1. Deploy the latest `config.py` and `scripts/sync_live_to_drive.py` to `~/quant` on your cloud VM.
2. Append the Web App URL and secret token to `~/quant/.env`:

```bash
cat >> ~/quant/.env <<'EOF'
DRIVE_BACKUP_WEBHOOK_URL=https://script.google.com/macros/s/YOUR_SCRIPT_ID/exec
DRIVE_BACKUP_TOKEN=YOUR_SECRET_TOKEN
EOF
```

3. Run a manual test sync:

```bash
cd ~/quant
.venv/bin/python scripts/sync_live_to_drive.py
```

Once `[ok] ... -> created` appears, verify that the files are present in `quant_sft/quant_live_backup/` on Google Drive.

---

## Step 3: Schedule Daily Post-Close Sync (Cron)

With the GCP instance scheduled to power off daily at `09:20 SGT` (`01:20 UTC`), schedule the backup job for `09:05 SGT` (after US Monday–Friday market close = `01:05 UTC`, Tuesday–Saturday):

```bash
(crontab -l 2>/dev/null; echo "5 1 * * 2-6 /home/<USER>/quant/.venv/bin/python /home/<USER>/quant/scripts/sync_live_to_drive.py >> /home/<USER>/quant/drive_sync.log 2>&1") | crontab -
crontab -l
```
