using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Net;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace TidKopruSetup
{
    public class SetupForm : Form
    {
        private const string RepoUrl = "https://github.com/Deniz1357911/tid-kopru-2204a.git";
        private const string BundleUrl = "https://github.com/Deniz1357911/tid-kopru-2204a/releases/download/v1.0.0/TID-Kopru-Offline-Bundle-v1.0.0.zip";
        private const string GuidePdfUrl = "https://github.com/Deniz1357911/tid-kopru-2204a/releases/download/v1.0.0/TID_Kopru_Sistem_ve_Kullanim_Kilavuzu.pdf";
        private const string HandTaskUrl = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
        private const string FaceTaskUrl = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

        private TextBox _pathBox;
        private RadioButton _rbQuick;
        private RadioButton _rbDev;
        private CheckBox _chkDesktop;
        private CheckBox _chkStartMenu;
        private CheckBox _chkAutoLaunch;
        private ProgressBar _progress;
        private TextBox _logBox;
        private Button _btnInstall;
        private Button _btnClose;
        private bool _installing;

        public SetupForm()
        {
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12 | (SecurityProtocolType)3072;

            Text = "TİD-Köprü Kurulum Sihirbazı v1.0.0";
            Size = new Size(640, 560);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(246, 245, 241);
            Font = new Font("Segoe UI", 9.5f);

            var header = new Panel
            {
                Dock = DockStyle.Top,
                Height = 86,
                BackColor = Color.FromArgb(15, 23, 42)
            };
            header.Controls.Add(new Label
            {
                Text = "TİD-Köprü Kurulum Sihirbazı (v1.0.0)",
                ForeColor = Color.White,
                Font = new Font("Segoe UI", 14.5f, FontStyle.Bold),
                AutoSize = true,
                Location = new Point(20, 14)
            });
            header.Controls.Add(new Label
            {
                Text = "Türk İşaret Dili Çevrimdışı Çeviri Asistanı · Gerekli Tüm Bileşenleri Otomatik Kurar ve Çalıştırır",
                ForeColor = Color.FromArgb(94, 234, 212),
                Font = new Font("Segoe UI", 9f),
                AutoSize = true,
                Location = new Point(20, 48)
            });
            Controls.Add(header);

            int y = 102;
            Controls.Add(new Label
            {
                Text = "Kurulum Klasörü:",
                Location = new Point(20, y),
                AutoSize = true,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
            });
            y += 24;

            _pathBox = new TextBox
            {
                Text = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "TID-Kopru"),
                Location = new Point(20, y),
                Size = new Size(485, 28)
            };
            Controls.Add(_pathBox);

            var btnBrowse = new Button
            {
                Text = "Gözat...",
                Location = new Point(515, y - 1),
                Size = new Size(90, 28)
            };
            btnBrowse.Click += (s, e) =>
            {
                using (var dlg = new FolderBrowserDialog { SelectedPath = _pathBox.Text })
                {
                    if (dlg.ShowDialog() == DialogResult.OK) _pathBox.Text = dlg.SelectedPath;
                }
            };
            Controls.Add(btnBrowse);
            y += 40;

            var grp = new GroupBox
            {
                Text = "Kurulum Modu",
                Location = new Point(20, y),
                Size = new Size(585, 102),
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold)
            };
            _rbQuick = new RadioButton
            {
                Text = "Hızlı Çevrimdışı Tam Kurulum (Önerilen — Node.js gerekmez, tüm AI/WASM modelleri iner)",
                Location = new Point(14, 26),
                Size = new Size(560, 28),
                Checked = true,
                Font = new Font("Segoe UI", 9f, FontStyle.Regular)
            };
            _rbDev = new RadioButton
            {
                Text = "Geliştirici Kaynak Kurulumu (Git + Node.js otomatik kurar, repoyu klonlayıp derler)",
                Location = new Point(14, 58),
                Size = new Size(560, 28),
                Font = new Font("Segoe UI", 9f, FontStyle.Regular)
            };
            grp.Controls.Add(_rbQuick);
            grp.Controls.Add(_rbDev);
            Controls.Add(grp);
            y += 112;

            _chkDesktop = new CheckBox { Text = "Masaüstü kısayolu oluştur (TİD-Köprü)", Location = new Point(24, y), Size = new Size(290, 24), Checked = true };
            _chkStartMenu = new CheckBox { Text = "Başlat Menüsü kısayolu oluştur", Location = new Point(320, y), Size = new Size(280, 24), Checked = true };
            Controls.Add(_chkDesktop);
            Controls.Add(_chkStartMenu);
            y += 26;

            _chkAutoLaunch = new CheckBox { Text = "Kurulum tamamlandığında TİD-Köprü uygulamasını otomatik başlat", Location = new Point(24, y), Size = new Size(560, 24), Checked = true };
            Controls.Add(_chkAutoLaunch);
            y += 32;

            _progress = new ProgressBar
            {
                Location = new Point(20, y),
                Size = new Size(585, 20),
                Minimum = 0,
                Maximum = 100
            };
            Controls.Add(_progress);
            y += 28;

            _logBox = new TextBox
            {
                Location = new Point(20, y),
                Size = new Size(585, 118),
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Vertical,
                BackColor = Color.FromArgb(15, 23, 42),
                ForeColor = Color.FromArgb(226, 232, 240),
                Font = new Font("Consolas", 8.5f)
            };
            Controls.Add(_logBox);
            y += 128;

            _btnInstall = new Button
            {
                Text = "Kurulumu Başlat",
                Location = new Point(340, y),
                Size = new Size(155, 38),
                BackColor = Color.FromArgb(15, 118, 110),
                ForeColor = Color.White,
                FlatStyle = FlatStyle.Flat,
                Font = new Font("Segoe UI", 9.5f, FontStyle.Bold),
                Cursor = Cursors.Hand
            };
            _btnInstall.FlatAppearance.BorderSize = 0;
            _btnInstall.Click += async (s, e) => await RunInstallAsync();
            Controls.Add(_btnInstall);

            _btnClose = new Button
            {
                Text = "Kapat",
                Location = new Point(505, y),
                Size = new Size(100, 38),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.White,
                Cursor = Cursors.Hand
            };
            _btnClose.FlatAppearance.BorderColor = Color.FromArgb(203, 213, 225);
            _btnClose.Click += (s, e) => Close();
            Controls.Add(_btnClose);

            Log("TİD-Köprü Kurulum Sihirbazı hazır. Başlamak için 'Kurulumu Başlat' düğmesine tıklayın.");
        }

        private void Log(string msg)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<string>(Log), msg);
                return;
            }
            _logBox.AppendText("[" + DateTime.Now.ToString("HH:mm:ss") + "] " + msg + Environment.NewLine);
        }

        private void SetProgress(int val)
        {
            if (InvokeRequired)
            {
                BeginInvoke(new Action<int>(SetProgress), val);
                return;
            }
            _progress.Value = Math.Max(0, Math.Min(100, val));
        }

        private async Task RunInstallAsync()
        {
            if (_installing) return;
            _installing = true;
            _btnInstall.Enabled = false;
            _btnClose.Enabled = false;
            SetProgress(5);

            string installDir = _pathBox.Text.Trim();
            try
            {
                Directory.CreateDirectory(installDir);
                Log("Kurulum klasörü hazırlandı: " + installDir);

                if (_rbQuick.Checked)
                {
                    await InstallQuickBundleAsync(installDir);
                }
                else
                {
                    await InstallDeveloperSourceAsync(installDir);
                }

                await VerifyCriticalModelsAsync(Path.Combine(installDir, "dist", "models"));
                SetProgress(88);

                CreateUninstaller(installDir);
                string launcherExe = Path.Combine(installDir, "TID-Kopru-Launcher.exe");

                if (_chkDesktop.Checked && File.Exists(launcherExe))
                {
                    string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
                    CreateShortcut(Path.Combine(desktop, "TİD-Köprü.lnk"), launcherExe, installDir, "TİD-Köprü Çevrimdışı Türk İşaret Dili Çeviri Asistanı");
                    Log("Masaüstü kısayolu oluşturuldu.");
                }
                if (_chkStartMenu.Checked && File.Exists(launcherExe))
                {
                    string startDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), "TID-Kopru");
                    Directory.CreateDirectory(startDir);
                    CreateShortcut(Path.Combine(startDir, "TİD-Köprü.lnk"), launcherExe, installDir, "TİD-Köprü Çevrimdışı Çeviri Asistanı");
                    Log("Başlat Menüsü kısayolu oluşturuldu.");
                }

                SetProgress(100);
                Log("KURULUM BAŞARIYLA TAMAMLANDI! TİD-Köprü %100 çevrimdışı kullanıma hazır.");

                if (_chkAutoLaunch.Checked && File.Exists(launcherExe))
                {
                    Log("TİD-Köprü başlatılıyor...");
                    Process.Start(new ProcessStartInfo(launcherExe) { WorkingDirectory = installDir, UseShellExecute = true });
                }

                MessageBox.Show(
                    "TİD-Köprü kurulumu başarıyla tamamlandı!\n\nKurulum klasörü: " + installDir +
                    "\nArtık internet bağlantısı olmadan (Uçak Modu dahil) kullanabilirsiniz.",
                    "Kurulum Tamamlandı",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Information
                );
            }
            catch (Exception ex)
            {
                Log("HATA: " + ex.Message);
                MessageBox.Show("Kurulum sırasında bir hata oluştu:\n\n" + ex.Message, "Kurulum Hatası", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
            finally
            {
                _installing = false;
                _btnInstall.Enabled = true;
                _btnClose.Enabled = true;
            }
        }

        private async Task InstallQuickBundleAsync(string installDir)
        {
            string localBundle = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "TID-Kopru-Offline-Bundle-v1.0.0.zip");
            string zipPath = Path.Combine(Path.GetTempPath(), "TID-Kopru-Offline-Bundle-v1.0.0.zip");

            if (File.Exists(localBundle))
            {
                Log("Yerel çevrimdışı kurulum paketi bulundu, indirme atlanıyor...");
                zipPath = localBundle;
                SetProgress(45);
            }
            else
            {
                Log("Çevrimdışı paket GitHub Releases üzerinden indiriliyor...");
                await DownloadFileWithProgressAsync(BundleUrl, zipPath, 10, 55);
                Log("Çevrimdışı paket indirildi.");
            }

            Log("Dosyalar çıkartılıyor (MediaPipe WASM, ONNX Runtime, TID-TinyFormer ve arayüz)...");
            await Task.Run(() =>
            {
                using (var archive = ZipFile.OpenRead(zipPath))
                {
                    foreach (var entry in archive.Entries)
                    {
                        string destPath = Path.GetFullPath(Path.Combine(installDir, entry.FullName));
                        if (!destPath.StartsWith(Path.GetFullPath(installDir), StringComparison.OrdinalIgnoreCase))
                            continue;
                        if (string.IsNullOrEmpty(entry.Name))
                        {
                            Directory.CreateDirectory(destPath);
                        }
                        else
                        {
                            Directory.CreateDirectory(Path.GetDirectoryName(destPath));
                            entry.ExtractToFile(destPath, true);
                        }
                    }
                }
            });
            SetProgress(78);

            // Download PDF guide into docs\ if not present in bundle
            string docsDir = Path.Combine(installDir, "docs");
            Directory.CreateDirectory(docsDir);
            string guidePdf = Path.Combine(docsDir, "TID_Kopru_Sistem_ve_Kullanim_Kilavuzu.pdf");
            if (!File.Exists(guidePdf))
            {
                try
                {
                    Log("Kullanım ve Sistem Mimarisi PDF kılavuzu indiriliyor...");
                    await DownloadFileWithProgressAsync(GuidePdfUrl, guidePdf, 78, 84);
                }
                catch { Log("Not: PDF kılavuzu isteğe bağlı olarak atlandı."); }
            }
        }

        private async Task InstallDeveloperSourceAsync(string installDir)
        {
            Log("Geliştirici modu: Git ve Node.js kontrol ediliyor...");
            if (!CommandExists("git", "--version"))
            {
                Log("Git bulunamadı. winget ile otomatik kuruluyor...");
                await RunShellAsync("winget", "install --id Git.Git -e --source winget --accept-source-agreements --accept-package-agreements", installDir);
                RefreshEnvironmentPath();
            }
            SetProgress(20);

            if (!CommandExists("node", "--version"))
            {
                Log("Node.js bulunamadı. winget ile otomatik kuruluyor...");
                await RunShellAsync("winget", "install --id OpenJS.NodeJS.LTS -e --source winget --accept-source-agreements --accept-package-agreements", installDir);
                RefreshEnvironmentPath();
            }
            SetProgress(35);

            string srcDir = Path.Combine(installDir, "source");
            if (Directory.Exists(srcDir)) Directory.Delete(srcDir, true);
            Log("GitHub deposu klonlanıyor: " + RepoUrl);
            await RunShellAsync("git", "clone --depth 1 \"" + RepoUrl + "\" \"" + srcDir + "\"", installDir);
            SetProgress(50);

            string webDir = Path.Combine(srcDir, "webapp");
            Log("npm paketleri kuruluyor (NODE_OPTIONS=--use-system-ca)...");
            await RunShellAsync("cmd.exe", "/c set NODE_OPTIONS=--use-system-ca && npm install --no-audit --no-fund", webDir);
            SetProgress(68);

            Log("Çevrimdışı WASM/AI varlıkları senkronize ediliyor ve üretim derlemesi alınıyor...");
            await RunShellAsync("cmd.exe", "/c set NODE_OPTIONS=--use-system-ca && node scripts/sync-offline-assets.mjs && npm run build", webDir);
            SetProgress(78);

            string dstDist = Path.Combine(installDir, "dist");
            if (Directory.Exists(dstDist)) Directory.Delete(dstDist, true);
            CopyDirectory(Path.Combine(webDir, "dist"), dstDist);

            string csc = @"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe";
            string launcherCs = Path.Combine(srcDir, "installer", "TIDKopruLauncher.cs");
            string launcherOut = Path.Combine(installDir, "TID-Kopru-Launcher.exe");
            if (File.Exists(csc) && File.Exists(launcherCs))
            {
                Log("Yerel çevrimdışı başlatıcı (TID-Kopru-Launcher.exe) derleniyor...");
                await RunShellAsync(csc, "/nologo /target:winexe /optimize+ /r:System.Windows.Forms.dll /r:System.Drawing.dll /out:\"" + launcherOut + "\" \"" + launcherCs + "\"", srcDir);
            }
            string docsSrc = Path.Combine(srcDir, "docs");
            if (Directory.Exists(docsSrc)) CopyDirectory(docsSrc, Path.Combine(installDir, "docs"));
            SetProgress(84);
        }

        private async Task VerifyCriticalModelsAsync(string modelsDir)
        {
            Directory.CreateDirectory(modelsDir);
            string hand = Path.Combine(modelsDir, "hand_landmarker.task");
            string face = Path.Combine(modelsDir, "face_landmarker.task");
            if (!File.Exists(hand))
            {
                Log("MediaPipe hand_landmarker.task indiriliyor...");
                await DownloadFileWithProgressAsync(HandTaskUrl, hand, 84, 86);
            }
            if (!File.Exists(face))
            {
                Log("MediaPipe face_landmarker.task indiriliyor...");
                await DownloadFileWithProgressAsync(FaceTaskUrl, face, 86, 88);
            }
            Log("Tüm çevrimdışı yapay zeka modelleri doğrulandı.");
        }

        private async Task DownloadFileWithProgressAsync(string url, string dest, int startPct, int endPct)
        {
            using (var wc = new WebClient())
            {
                wc.Headers.Add("User-Agent", "TID-Kopru-Setup/1.0");
                wc.DownloadProgressChanged += (s, e) =>
                {
                    int pct = startPct + (int)((endPct - startPct) * (e.ProgressPercentage / 100.0));
                    SetProgress(pct);
                };
                await wc.DownloadFileTaskAsync(new Uri(url), dest);
            }
        }

        private static void RefreshEnvironmentPath()
        {
            string machinePath = Environment.GetEnvironmentVariable("Path", EnvironmentVariableTarget.Machine) ?? "";
            string userPath = Environment.GetEnvironmentVariable("Path", EnvironmentVariableTarget.User) ?? "";
            Environment.SetEnvironmentVariable("Path", machinePath + ";" + userPath, EnvironmentVariableTarget.Process);
        }

        private bool CommandExists(string exe, string args)
        {
            try
            {
                var p = Process.Start(new ProcessStartInfo(exe, args)
                {
                    CreateNoWindow = true,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                });
                p.WaitForExit(5000);
                return p.ExitCode == 0;
            }
            catch { return false; }
        }

        private Task RunShellAsync(string exe, string args, string workDir)
        {
            return Task.Run(() =>
            {
                var psi = new ProcessStartInfo(exe, args)
                {
                    WorkingDirectory = workDir,
                    CreateNoWindow = true,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                using (var p = Process.Start(psi))
                {
                    p.OutputDataReceived += (s, e) => { if (!string.IsNullOrWhiteSpace(e.Data)) Log(e.Data); };
                    p.ErrorDataReceived += (s, e) => { if (!string.IsNullOrWhiteSpace(e.Data)) Log(e.Data); };
                    p.BeginOutputReadLine();
                    p.BeginErrorReadLine();
                    p.WaitForExit();
                    if (p.ExitCode != 0) throw new Exception(exe + " çıkış kodu " + p.ExitCode + " ile başarısız oldu.");
                }
            });
        }

        private static void CopyDirectory(string src, string dst)
        {
            Directory.CreateDirectory(dst);
            foreach (var file in Directory.GetFiles(src))
                File.Copy(file, Path.Combine(dst, Path.GetFileName(file)), true);
            foreach (var dir in Directory.GetDirectories(src))
                CopyDirectory(dir, Path.Combine(dst, Path.GetFileName(dir)));
        }

        private static void CreateShortcut(string lnkPath, string targetExe, string workDir, string desc)
        {
            Type shellType = Type.GetTypeFromProgID("WScript.Shell");
            dynamic shell = Activator.CreateInstance(shellType);
            dynamic shortcut = shell.CreateShortcut(lnkPath);
            shortcut.TargetPath = targetExe;
            shortcut.WorkingDirectory = workDir;
            shortcut.Description = desc;
            shortcut.Save();
        }

        private static void CreateUninstaller(string installDir)
        {
            string script = "@echo off\r\n" +
                            "echo TID-Kopru kaldiriliyor...\r\n" +
                            "del /f /q \"%USERPROFILE%\\Desktop\\TİD-Köprü.lnk\" 2>nul\r\n" +
                            "rmdir /s /q \"%APPDATA%\\Microsoft\\Windows\\Start Menu\\Programs\\TID-Kopru\" 2>nul\r\n" +
                            "echo Kurulum klasoru temizleniyor: " + installDir + "\r\n" +
                            "start /b \"\" cmd /c \"ping 127.0.0.1 -n 3 >nul & rmdir /s /q \\\"" + installDir + "\\\"\"\r\n" +
                            "echo Kaldirma tamamlandi.\r\n";
            File.WriteAllText(Path.Combine(installDir, "Kaldir.bat"), script);
        }

        [STAThread]
        public static void Main()
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new SetupForm());
        }
    }
}
