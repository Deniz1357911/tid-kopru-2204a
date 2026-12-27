using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System.Windows.Forms;

namespace TidKopruLauncher
{
    public class LauncherForm : Form
    {
        private readonly string _distDir;
        private readonly string _baseDir;
        private HttpListener _listener;
        private Thread _serverThread;
        private volatile bool _running;
        private int _port;
        private string _url;

        private Label _statusLabel;
        private Label _urlLabel;
        private Label _auditLabel;

        private static readonly Dictionary<string, string> MimeTypes = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            { ".html", "text/html; charset=utf-8" },
            { ".js", "application/javascript; charset=utf-8" },
            { ".mjs", "application/javascript; charset=utf-8" },
            { ".css", "text/css; charset=utf-8" },
            { ".json", "application/json; charset=utf-8" },
            { ".svg", "image/svg+xml" },
            { ".png", "image/png" },
            { ".jpg", "image/jpeg" },
            { ".ico", "image/x-icon" },
            { ".wasm", "application/wasm" },
            { ".onnx", "application/octet-stream" },
            { ".task", "application/octet-stream" },
            { ".pdf", "application/pdf" }
        };

        public LauncherForm()
        {
            _baseDir = AppDomain.CurrentDomain.BaseDirectory;
            _distDir = Path.Combine(_baseDir, "dist");
            if (!Directory.Exists(_distDir))
            {
                string devDist = Path.GetFullPath(Path.Combine(_baseDir, "..", "webapp", "dist"));
                if (Directory.Exists(devDist)) _distDir = devDist;
            }

            Text = "TİD-Köprü — Çevrimdışı Yerel Sunucu v1.0.0";
            Size = new Size(490, 320);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(246, 245, 241);
            Font = new Font("Segoe UI", 9.5f);

            var header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 76,
                BackColor = Color.FromArgb(15, 23, 42),
                Padding = new Padding(18, 14, 18, 10)
            };
            var title = new Label
            {
                Text = "TİD-Köprü | Çevrimdışı Çeviri Asistanı",
                ForeColor = Color.White,
                Font = new Font("Segoe UI", 13f, FontStyle.Bold),
                AutoSize = true,
                Location = new Point(18, 14)
            };
            var sub = new Label
            {
                Text = "TÜBİTAK 2204-A · MediaPipe + TID-TinyFormer (ONNX)",
                ForeColor = Color.FromArgb(94, 234, 212),
                Font = new Font("Segoe UI", 9f),
                AutoSize = true,
                Location = new Point(18, 44)
            };
            header.Controls.Add(title);
            header.Controls.Add(sub);
            Controls.Add(header);

            _statusLabel = new Label
            {
                Text = "Yerel çevrimdışı sunucu başlatılıyor...",
                Location = new Point(20, 94),
                Size = new Size(440, 24),
                Font = new Font("Segoe UI", 10f, FontStyle.Bold),
                ForeColor = Color.FromArgb(15, 118, 110)
            };
            Controls.Add(_statusLabel);

            _urlLabel = new Label
            {
                Text = "Adres: hazırlanıyor...",
                Location = new Point(20, 122),
                Size = new Size(440, 22),
                ForeColor = Color.FromArgb(51, 65, 85)
            };
            Controls.Add(_urlLabel);

            _auditLabel = new Label
            {
                Text = "",
                Location = new Point(20, 150),
                Size = new Size(440, 46),
                ForeColor = Color.FromArgb(71, 85, 105),
                Font = new Font("Segoe UI", 8.8f)
            };
            Controls.Add(_auditLabel);

            var btnOpen = new Button
            {
                Text = "Tarayıcıda Aç",
                Location = new Point(20, 212),
                Size = new Size(140, 40),
                BackColor = Color.FromArgb(15, 118, 110),
                ForeColor = Color.White,
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                Cursor = Cursors.Hand
            };
            btnOpen.FlatAppearance.BorderSize = 0;
            btnOpen.Click += (s, e) => OpenAppInBrowser();
            Controls.Add(btnOpen);

            var btnPdf = new Button
            {
                Text = "Kılavuz PDF",
                Location = new Point(170, 212),
                Size = new Size(135, 40),
                BackColor = Color.White,
                ForeColor = Color.FromArgb(15, 23, 42),
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                Cursor = Cursors.Hand
            };
            btnPdf.FlatAppearance.BorderColor = Color.FromArgb(203, 213, 225);
            btnPdf.Click += (s, e) => OpenGuidePdf();
            Controls.Add(btnPdf);

            var btnStop = new Button
            {
                Text = "Durdur ve Çık",
                Location = new Point(315, 212),
                Size = new Size(140, 40),
                BackColor = Color.FromArgb(185, 28, 28),
                ForeColor = Color.White,
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                Cursor = Cursors.Hand
            };
            btnStop.FlatAppearance.BorderSize = 0;
            btnStop.Click += (s, e) => Close();
            Controls.Add(btnStop);

            Load += OnFormLoad;
            FormClosing += OnFormClosing;
        }

        private void OnFormLoad(object sender, EventArgs e)
        {
            if (!Directory.Exists(_distDir) || !File.Exists(Path.Combine(_distDir, "index.html")))
            {
                _statusLabel.ForeColor = Color.FromArgb(185, 28, 28);
                _statusLabel.Text = "Hata: Çevrimdışı uygulama paketi (dist) bulunamadı!";
                _auditLabel.Text = "Lütfen TID-Kopru-Setup.exe kurulumunu tekrar çalıştırın.";
                return;
            }

            bool hasHand = File.Exists(Path.Combine(_distDir, "models", "hand_landmarker.task"));
            bool hasFace = File.Exists(Path.Combine(_distDir, "models", "face_landmarker.task"));
            bool hasOnnx = File.Exists(Path.Combine(_distDir, "models", "tid_model.onnx"));
            _auditLabel.Text = string.Format(
                "Çevrimdışı Yapay Zeka Paketleri: MediaPipe El ({0}) · Yüz/NMM ({1}) · TID-TinyFormer ONNX ({2})\n" +
                "İnternet bağlantısı olmadan (Uçak Modu dahil) güvenle kullanabilirsiniz.",
                hasHand ? "Hazır" : "Eksik",
                hasFace ? "Hazır" : "Eksik",
                hasOnnx ? "Hazır" : "Eksik"
            );

            try
            {
                StartServer();
                _statusLabel.Text = "Aktif — %100 Çevrimdışı Yerel Sunucu Çalışıyor";
                _urlLabel.Text = "Yerel Adres: " + _url;
                OpenAppInBrowser();
            }
            catch (Exception ex)
            {
                _statusLabel.ForeColor = Color.FromArgb(185, 28, 28);
                _statusLabel.Text = "Sunucu başlatılamadı: " + ex.Message;
            }
        }

        private int FindAvailablePort(int preferred)
        {
            try
            {
                var l = new TcpListener(IPAddress.Loopback, preferred);
                l.Start();
                l.Stop();
                return preferred;
            }
            catch
            {
                var l = new TcpListener(IPAddress.Loopback, 0);
                l.Start();
                int p = ((IPEndPoint)l.LocalEndpoint).Port;
                l.Stop();
                return p;
            }
        }

        private void StartServer()
        {
            _port = FindAvailablePort(4173);
            _url = "http://127.0.0.1:" + _port + "/";
            _listener = new HttpListener();
            _listener.Prefixes.Add(_url);
            _listener.Start();
            _running = true;

            _serverThread = new Thread(ServeLoop) { IsBackground = true };
            _serverThread.Start();
        }

        private void ServeLoop()
        {
            while (_running && _listener != null && _listener.IsListening)
            {
                try
                {
                    var ctx = _listener.GetContext();
                    ThreadPool.QueueUserWorkItem(_ => HandleRequest(ctx));
                }
                catch
                {
                    if (!_running) break;
                }
            }
        }

        private void HandleRequest(HttpListenerContext ctx)
        {
            try
            {
                string rawPath = ctx.Request.Url.AbsolutePath;
                if (string.IsNullOrEmpty(rawPath) || rawPath == "/") rawPath = "/index.html";
                string relPath = Uri.UnescapeDataString(rawPath.TrimStart('/')).Replace('/', Path.DirectorySeparatorChar);
                string fullPath = Path.GetFullPath(Path.Combine(_distDir, relPath));

                if (!fullPath.StartsWith(Path.GetFullPath(_distDir), StringComparison.OrdinalIgnoreCase))
                {
                    ctx.Response.StatusCode = 403;
                    ctx.Response.Close();
                    return;
                }

                if (!File.Exists(fullPath))
                {
                    // SPA fallback for routes without extension
                    if (!Path.HasExtension(fullPath))
                    {
                        fullPath = Path.Combine(_distDir, "index.html");
                    }
                    else
                    {
                        ctx.Response.StatusCode = 404;
                        ctx.Response.Close();
                        return;
                    }
                }

                string ext = Path.GetExtension(fullPath);
                string mime;
                if (!MimeTypes.TryGetValue(ext, out mime)) mime = "application/octet-stream";

                ctx.Response.ContentType = mime;
                ctx.Response.Headers["Cross-Origin-Opener-Policy"] = "same-origin";
                ctx.Response.Headers["Cross-Origin-Embedder-Policy"] = "require-corp";
                ctx.Response.Headers["Cache-Control"] = "no-cache";

                if (string.Equals(ctx.Request.HttpMethod, "HEAD", StringComparison.OrdinalIgnoreCase))
                {
                    ctx.Response.ContentLength64 = new FileInfo(fullPath).Length;
                    ctx.Response.Close();
                    return;
                }

                byte[] data = File.ReadAllBytes(fullPath);
                ctx.Response.ContentLength64 = data.Length;
                ctx.Response.OutputStream.Write(data, 0, data.Length);
                ctx.Response.Close();
            }
            catch
            {
                try { ctx.Response.Abort(); } catch { }
            }
        }

        private void OpenAppInBrowser()
        {
            if (string.IsNullOrEmpty(_url)) return;
            try
            {
                Process.Start(new ProcessStartInfo(_url) { UseShellExecute = true });
            }
            catch { }
        }

        private void OpenGuidePdf()
        {
            string[] candidates =
            {
                Path.Combine(_baseDir, "docs", "TID_Kopru_Sistem_ve_Kullanim_Kilavuzu.pdf"),
                Path.Combine(_baseDir, "TID_Kopru_Sistem_ve_Kullanim_Kilavuzu.pdf"),
                Path.GetFullPath(Path.Combine(_baseDir, "..", "docs", "TID_Kopru_Sistem_ve_Kullanim_Kilavuzu.pdf"))
            };
            foreach (var p in candidates)
            {
                if (File.Exists(p))
                {
                    Process.Start(new ProcessStartInfo(p) { UseShellExecute = true });
                    return;
                }
            }
            MessageBox.Show("Kılavuz PDF dosyası kurulum klasöründe bulunamadı.", "TİD-Köprü", MessageBoxButtons.OK, MessageBoxIcon.Information);
        }

        private void OnFormClosing(object sender, FormClosingEventArgs e)
        {
            _running = false;
            try
            {
                if (_listener != null)
                {
                    _listener.Stop();
                    _listener.Close();
                }
            }
            catch { }
        }

        [STAThread]
        public static void Main(string[] args)
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new LauncherForm());
        }
    }
}
