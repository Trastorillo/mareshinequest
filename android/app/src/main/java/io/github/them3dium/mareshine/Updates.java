package io.github.them3dium.mareshine;

import static io.github.them3dium.mareshine.L.t;

import android.app.Activity;
import android.app.Dialog;
import android.app.PendingIntent;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageInstaller;
import android.os.Build;
import android.util.Log;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;

// Updates from the project's GitHub releases: when the launcher opens, the latest release is looked up
// (api.github.com, no account); when its version is newer than this app's and it carries an APK, a dialog offers it.
// "Update" downloads the APK into the app's cache and hands it to the package installer, which asks the player to
// confirm (the saves stay: it is an update, not a new install). "Skip this version" is remembered until a newer one.
final class Updates {
    private static final String TAG = "Updates";
    static final String REPO = "Trastorillo/mareshinequest";
    private static final String LATEST = "https://api.github.com/repos/" + REPO + "/releases/latest";
    private static final String PREF_SKIP = "update_skip_tag";
    private static boolean sChecked;  // once per process

    private Updates() {}

    // From the launcher's onCreate: in the background; the dialog on the UI thread if there is something new.
    static void check(Activity a) {
        if (sChecked) return;
        sChecked = true;
        final Context app = a.getApplicationContext();
        new Thread(() -> {
            try {
                JSONObject rel = new JSONObject(get(LATEST));
                if (rel.optBoolean("draft") || rel.optBoolean("prerelease")) return;
                final String tag = rel.optString("tag_name", "");
                final String mine = CrashLog.BuildConfigInfo.version(app);
                if (compare(tag, mine) <= 0) return;
                SharedPreferences p = app.getSharedPreferences("sunshine", Context.MODE_PRIVATE);
                if (tag.equals(p.getString(PREF_SKIP, ""))) return;
                String url = null;
                long size = 0;
                JSONArray assets = rel.optJSONArray("assets");
                for (int i = 0; assets != null && i < assets.length(); i++) {
                    JSONObject as = assets.getJSONObject(i);
                    if (as.optString("name", "").toLowerCase().endsWith(".apk")) {
                        url = as.optString("browser_download_url", null);
                        size = as.optLong("size", 0);
                        break;
                    }
                }
                if (url == null) return;  // a release without its APK yet
                final String apkUrl = url;
                final long apkSize = size;
                String notes = rel.optString("body", "").trim();
                if (notes.length() > 900) notes = notes.substring(0, 900) + "…";
                final String body = notes;
                a.runOnUiThread(() -> {
                    if (a.isFinishing() || a.isDestroyed()) return;
                    offer(a, tag, mine, apkUrl, apkSize, body);
                });
            } catch (Exception e) {
                Log.i(TAG, "no update check: " + e);
            }
        }, "update-check").start();
    }

    private static void offer(Activity a, String tag, String mine, String url, long size, String notes) {
        String msg = t("Version %s is out (you have %s).", version(tag), mine);
        if (size > 0) msg += "\n" + t("Download: %d MB.", Math.max(1, size / (1024 * 1024)));
        if (!notes.isEmpty()) msg += "\n\n" + notes;
        new DlDialog(a)
            .setTitle(t("Update available"))
            .setMessage(msg)
            .setPositiveButton(t("Update"), (d, w) -> download(a, url, tag))
            .setNeutralButton(t("Skip this version"), (d, w) ->
                a.getSharedPreferences("sunshine", Context.MODE_PRIVATE).edit().putString(PREF_SKIP, tag).apply())
            .setNegativeButton(t("Not now"), null)
            .create().show();
    }

    private static void download(Activity a, String url, String tag) {
        final Dialog wait = new DlDialog(a).setTitle(t("Update available"))
            .setMessage(t("Downloading %s…", version(tag))).setCancelable(false).create();
        wait.show();
        final Context app = a.getApplicationContext();
        new Thread(() -> {
            File apk = new File(app.getExternalCacheDir() != null ? app.getExternalCacheDir() : app.getCacheDir(),
                                "update.apk");
            try {
                HttpURLConnection c = open(url);
                try (InputStream in = c.getInputStream(); OutputStream out = new FileOutputStream(apk)) {
                    byte[] buf = new byte[1 << 16];
                    for (int n; (n = in.read(buf)) > 0;) out.write(buf, 0, n);
                } finally {
                    c.disconnect();
                }
                install(app, apk);
                a.runOnUiThread(wait::dismiss);
            } catch (Exception e) {
                Log.w(TAG, "update failed", e);
                a.runOnUiThread(() -> {
                    wait.dismiss();
                    Toast.makeText(app, t("The update could not be downloaded."), Toast.LENGTH_LONG).show();
                });
            }
        }, "update-download").start();
    }

    // The package installer: a session with the APK; it asks the player (InstallResult starts its confirmation).
    private static void install(Context c, File apk) throws Exception {
        PackageInstaller pi = c.getPackageManager().getPackageInstaller();
        PackageInstaller.SessionParams sp = new PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL);
        sp.setAppPackageName(c.getPackageName());
        int id = pi.createSession(sp);
        try (PackageInstaller.Session s = pi.openSession(id)) {
            try (InputStream in = new FileInputStream(apk); OutputStream out = s.openWrite("update.apk", 0, apk.length())) {
                byte[] buf = new byte[1 << 16];
                for (int n; (n = in.read(buf)) > 0;) out.write(buf, 0, n);
                s.fsync(out);
            }
            Intent i = new Intent(c, InstallResult.class);
            int flags = PendingIntent.FLAG_UPDATE_CURRENT | (Build.VERSION.SDK_INT >= 31 ? PendingIntent.FLAG_MUTABLE : 0);
            s.commit(PendingIntent.getBroadcast(c, id, i, flags).getIntentSender());
        }
    }

    // The installer's answer: its confirmation to show, or how it ended.
    public static final class InstallResult extends BroadcastReceiver {
        @Override public void onReceive(Context c, Intent i) {
            int status = i.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE);
            if (status == PackageInstaller.STATUS_PENDING_USER_ACTION) {
                Intent confirm = i.getParcelableExtra(Intent.EXTRA_INTENT);
                if (confirm != null) {
                    confirm.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    c.startActivity(confirm);
                }
            } else if (status != PackageInstaller.STATUS_SUCCESS) {
                Log.w(TAG, "install: " + status + " " + i.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE));
                if (status != PackageInstaller.STATUS_FAILURE_ABORTED)
                    Toast.makeText(c, t("The update could not be installed."), Toast.LENGTH_LONG).show();
            }
        }
    }

    private static HttpURLConnection open(String url) throws Exception {
        HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
        c.setConnectTimeout(8000);
        c.setReadTimeout(20000);
        c.setRequestProperty("User-Agent", "mareshinequest-updater");
        c.setRequestProperty("Accept", "application/vnd.github+json");
        c.setInstanceFollowRedirects(true);
        return c;
    }

    private static String get(String url) throws Exception {
        HttpURLConnection c = open(url);
        try (InputStream in = c.getInputStream()) {
            ByteArrayOutputStream b = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            for (int n; (n = in.read(buf)) > 0;) b.write(buf, 0, n);
            return b.toString("UTF-8");
        } finally {
            c.disconnect();
        }
    }

    // "v1.6.8-quest" → "1.6.8"
    private static String version(String tag) {
        String s = tag.startsWith("v") || tag.startsWith("V") ? tag.substring(1) : tag;
        int dash = s.indexOf('-');
        return dash >= 0 ? s.substring(0, dash) : s;
    }

    // > 0 when a is newer than b (numbers compared part by part; the "-quest" suffix ignored)
    static int compare(String a, String b) {
        String[] x = version(a).split("\\."), y = version(b == null ? "" : b).split("\\.");
        for (int i = 0; i < Math.max(x.length, y.length); i++) {
            int p = i < x.length ? num(x[i]) : 0, q = i < y.length ? num(y[i]) : 0;
            if (p != q) return p > q ? 1 : -1;
        }
        return 0;
    }

    private static int num(String s) {
        try { return Integer.parseInt(s.replaceAll("[^0-9]", "")); } catch (NumberFormatException e) { return 0; }
    }
}
