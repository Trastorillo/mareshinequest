package io.github.them3dium.mareshine;

import static io.github.them3dium.mareshine.L.t;

import android.app.PendingIntent;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.content.pm.PackageInstaller;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;

// Updates from the project's GitHub releases, in the game (after WakerQuest's update letter): when the game starts the
// latest release is looked up once (api.github.com, no account, nothing of the player sent). When its version is newer
// than this app's and it carries an APK, a letter is pinned at the top right corner of the screen or the window in the
// headset (gx_xr.cpp, the update card), "Update" and the version on it. The right hand's laser and its trigger on it
// download the APK into the app's cache (its percentage on the letter), check it (its size, this package, a higher
// versionCode) and hand it to the package installer, which asks the player to confirm (the saves stay: an update).
// The letter's state goes to the native side as a kind and a line (nativeUpdateState); its presses come back
// (nativeUpdateTakePress), polled while a letter is shown.
//   kinds: "" none; "new"; "download"; "ready" (downloaded, being installed); "permission" (install unknown apps
//   not allowed yet: its settings page opened); "error" (download, check or install failed: press again).
final class Updates {
    private static final String TAG = "Updates";
    static final String REPO = "Trastorillo/mareshinequest";
    private static final String LATEST = "https://api.github.com/repos/" + REPO + "/releases/latest";
    private static final String APK_NAME = "update.apk";
    private static boolean sChecked;  // once per process
    private static volatile String sKind = "";
    private static volatile String sUrl, sVersion;
    private static volatile long sSize;
    private static volatile boolean sBusy;

    private Updates() {}

    // the letter in the headset (gx_xr.cpp)
    static native void nativeUpdateState(String kind, String line);
    static native boolean nativeUpdateTakePress();

    private static void set(String kind, String line) {
        sKind = kind;
        Log.i(TAG, "update: " + kind + " " + line);
        try {
            nativeUpdateState(kind, line);
        } catch (UnsatisfiedLinkError e) {
            Log.w(TAG, "no native side for the update letter");
        }
    }

    static File apkFile(Context c) {
        File dir = c.getExternalCacheDir() != null ? c.getExternalCacheDir() : c.getCacheDir();
        return new File(dir, APK_NAME);
    }

    // From the game's onCreate (the native library loaded): in the background.
    static void check(Context ctx) {
        if (sChecked) return;
        sChecked = true;
        final Context app = ctx.getApplicationContext();
        File old = apkFile(app);  // a download left by an earlier run: not kept
        if (old.isFile() && !old.delete()) Log.w(TAG, "could not delete " + old);
        new Thread(() -> {
            try {
                JSONObject rel = new JSONObject(get(LATEST));
                if (rel.optBoolean("draft") || rel.optBoolean("prerelease")) return;
                final String tag = rel.optString("tag_name", "");
                final String mine = CrashLog.BuildConfigInfo.version(app);
                if (compare(tag, mine) <= 0) {
                    Log.i(TAG, "up to date: " + mine + " (latest " + tag + ")");
                    return;
                }
                JSONArray assets = rel.optJSONArray("assets");
                for (int i = 0; assets != null && i < assets.length(); i++) {
                    JSONObject as = assets.getJSONObject(i);
                    if (as.optString("name", "").toLowerCase().endsWith(".apk")) {
                        sUrl = as.optString("browser_download_url", null);
                        sSize = as.optLong("size", 0);
                        break;
                    }
                }
                if (sUrl == null || !sUrl.startsWith("https://")) return;  // a release without its APK yet
                sVersion = version(tag);
                set("new", t("Version %s", sVersion));
                pollPresses(app);
            } catch (Exception e) {
                Log.i(TAG, "no update check: " + e);
            }
        }, "update-check").start();
    }

    // The letter's presses, while it is up: the next step for its state.
    private static void pollPresses(Context app) throws InterruptedException {
        while (true) {
            Thread.sleep(100);
            boolean pressed;
            try {
                pressed = nativeUpdateTakePress();
            } catch (UnsatisfiedLinkError e) {
                return;
            }
            if (!pressed || sBusy) continue;
            String k = sKind;
            if (k.equals("new") || (k.equals("error") && !apkFile(app).isFile())) {
                download(app);
            } else if (k.equals("permission") || k.equals("error") || k.equals("ready")) {
                install(app);
            }
        }
    }

    private static void download(Context app) {
        sBusy = true;
        File apk = apkFile(app);
        try {
            set("download", t("Downloading %d%%", 0));
            if (apk.exists() && !apk.delete()) throw new IOException("old file");
            long got = 0, total = sSize;
            int shown = 0;
            HttpURLConnection c = open(sUrl);
            try (InputStream in = c.getInputStream(); OutputStream out = new FileOutputStream(apk)) {
                if (total <= 0) total = c.getContentLengthLong();
                byte[] buf = new byte[1 << 16];
                for (int n; (n = in.read(buf)) > 0;) {
                    out.write(buf, 0, n);
                    got += n;
                    int pct = total > 0 ? (int) Math.min(100, got * 100 / total) : 0;
                    if (pct != shown) {
                        shown = pct;
                        set("download", t("Downloading %d%%", pct));
                    }
                }
            } finally {
                c.disconnect();
            }
            String bad = verify(app, apk, got);
            if (bad != null) throw new IOException(bad);
            sBusy = false;
            install(app);  // straight on: the installer asks the player
        } catch (Exception e) {
            Log.w(TAG, "update download failed", e);
            if (!apk.delete()) Log.w(TAG, "could not delete " + apk);
            set("error", t("Error: press again"));
        } finally {
            sBusy = false;
        }
    }

    // Why the downloaded APK does not fit (null: it does).
    private static String verify(Context c, File apk, long got) {
        if (got <= 0 || apk.length() != got || (sSize > 0 && got != sSize)) return "size";
        PackageInfo pi = c.getPackageManager().getPackageArchiveInfo(apk.getPath(), 0);
        if (pi == null) return "unreadable";
        if (!c.getPackageName().equals(pi.packageName)) return "package";
        long code = Build.VERSION.SDK_INT >= 28 ? pi.getLongVersionCode() : pi.versionCode;
        if (code <= installedCode(c)) return "version";
        return null;
    }

    private static long installedCode(Context c) {
        try {
            PackageInfo pi = c.getPackageManager().getPackageInfo(c.getPackageName(), 0);
            return Build.VERSION.SDK_INT >= 28 ? pi.getLongVersionCode() : pi.versionCode;
        } catch (PackageManager.NameNotFoundException e) {
            return Long.MAX_VALUE;
        }
    }

    // Without "install unknown apps" for this app, its page in the system settings (the letter says to allow it and
    // press again); with it, a PackageInstaller session (InstallResult starts its confirmation).
    private static void install(Context app) {
        File apk = apkFile(app);
        if (!apk.isFile()) {
            set("error", t("Error: press again"));
            return;
        }
        if (!app.getPackageManager().canRequestPackageInstalls()) {
            set("permission", t("Allow installing, then press"));
            try {
                Intent i = new Intent(android.provider.Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                                      Uri.parse("package:" + app.getPackageName()));
                i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                app.startActivity(i);
            } catch (Throwable e) {
                Log.w(TAG, "the unknown apps setting could not be opened", e);
            }
            return;
        }
        sBusy = true;
        set("ready", t("Installing..."));
        try {
            session(app, apk);
        } catch (Exception e) {
            Log.w(TAG, "update install failed", e);
            set("error", t("Error: press again"));
        } finally {
            sBusy = false;
        }
    }

    // The package installer: a session with the APK; it asks the player (InstallResult starts its confirmation).
    private static void session(Context c, File apk) throws IOException {
        PackageInstaller pi = c.getPackageManager().getPackageInstaller();
        PackageInstaller.SessionParams sp = new PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL);
        sp.setAppPackageName(c.getPackageName());
        sp.setSize(apk.length());
        int id = pi.createSession(sp);
        try (PackageInstaller.Session s = pi.openSession(id)) {
            try (InputStream in = new FileInputStream(apk); OutputStream out = s.openWrite(APK_NAME, 0, apk.length())) {
                byte[] buf = new byte[1 << 16];
                for (int n; (n = in.read(buf)) > 0;) out.write(buf, 0, n);
                s.fsync(out);
            }
            Intent i = new Intent(c, InstallResult.class);
            int flags = PendingIntent.FLAG_UPDATE_CURRENT | (Build.VERSION.SDK_INT >= 31 ? PendingIntent.FLAG_MUTABLE : 0);
            s.commit(PendingIntent.getBroadcast(c, id, i, flags).getIntentSender());
        } catch (IOException | RuntimeException e) {
            pi.abandonSession(id);
            throw e;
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
                    try {
                        c.startActivity(confirm);
                    } catch (Throwable e) {
                        set("error", t("Error: press again"));
                    }
                }
            } else if (status == PackageInstaller.STATUS_FAILURE_ABORTED) {
                set("ready", t("Version %s", sVersion != null ? sVersion : "?"));  // cancelled: press again
            } else if (status != PackageInstaller.STATUS_SUCCESS) {
                Log.w(TAG, "install: " + status + " " + i.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE));
                set("error", t("Error: press again"));
            }
        }
    }

    private static HttpURLConnection open(String url) throws IOException {
        HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
        c.setConnectTimeout(8000);
        c.setReadTimeout(20000);
        c.setRequestProperty("User-Agent", "mareshinequest-updater");  // generic: nothing of the player
        c.setRequestProperty("Accept", "application/vnd.github+json");
        c.setInstanceFollowRedirects(true);
        return c;
    }

    private static String get(String url) throws IOException {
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
