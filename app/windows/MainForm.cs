using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Linq;
using System.Windows.Forms;
using static GPUEnsembleApp.Ui;

namespace GPUEnsembleApp
{
    enum Page { Home, Models, Link, Log }

    /// <summary>The window: a title bar, a menu on the left, one page on the right, and an icon in the notification area.</summary>
    sealed partial class MainForm : Form
    {
        readonly ServerService server = new ServerService();
        readonly WorkerService worker = new WorkerService();
        readonly MonitorService monitor = new MonitorService();
        PullService? pull;

        State? state;
        bool reading;
        /// <summary>When the reading that runs began: the first one's line on Home counts the seconds.</summary>
        DateTime readingSince;
        string readError = "";

        Page page = Page.Home;
        readonly Panel content = new DoubleBufferedPanel { Dock = DockStyle.Fill, AutoScroll = true };
        readonly FlowLayoutPanel nav = new FlowLayoutPanel();
        readonly Label summary = new Label();
        readonly Dictionary<Page, NavItem> navItems = new Dictionary<Page, NavItem>();
        readonly TextBox logBox = new TextBox();
        readonly NotifyIcon tray = new NotifyIcon();
        readonly ToolStripMenuItem trayStatus = new ToolStripMenuItem { Enabled = false };
        readonly ToolStripMenuItem trayChat;
        readonly ToolStripMenuItem trayStartStop;
        readonly ToolStripMenuItem trayOpen;
        readonly ToolStripMenuItem trayExit;
        readonly ContextMenuStrip trayMenu;
        readonly LinkLabel language = new LinkLabel();
        readonly Timer refreshLater = new Timer { Interval = 300 };
        bool told, exiting;

        /// <summary>What this PC does (<see cref="Settings.Role"/>): auto, main or lend; "" until the user chooses.</summary>
        string role = Settings.Role ?? "";
        /// <summary>Whether this PC lends its GPUs when no model runs here: only once the user chose Auto or Lend.</summary>
        bool Lends => role == "auto" || role == "lend";
        /// <summary>A model to start once the lending has stopped (auto role): its id, or "" for the recommended one.</summary>
        string? afterLending;
        /// <summary>The lending was stopped to start again with new settings (<see cref="RestartLending"/>).</summary>
        bool restartLending;
        /// <summary>The Start button was pressed while another PC used this PC's GPUs.</summary>
        bool heldBack;
        readonly Timer later = new Timer { Interval = 1500 };
        Action? laterAction;
        /// <summary>Looks for new PCs now and then while nothing runs and the window is open.</summary>
        readonly Timer lookAgain = new Timer { Interval = 120_000 };

        /// <summary>With <c>--tray</c> (Windows' start at sign-in) the window stays hidden; the icon opens it.</summary>
        public bool StartHidden { get; set; }
        bool started;

        /// <summary>This PC only lends its GPUs (the user chose so): it runs no model and asks no other PC.</summary>
        bool LendOnly => worker.Running && role == "lend";
        /// <summary>The GPUs are kept for other PCs: lending only, or another PC uses them now.</summary>
        bool Held => LendOnly || worker.InUse;

        /// <summary>
        /// With <c>--capture FOLDER</c> the app saves a picture of each page there once it has read the state,
        /// then exits: for checking the look on a PC nobody is watching.
        /// </summary>
        public string? CaptureTo { get; set; }

        /// <summary>
        /// With <c>--start-model ID</c> the app starts that model as soon as it has read the state, as a click on
        /// its Start button would. With <c>--capture</c> too, the app asks the ready model one short question (the
        /// monitor has no speed before the first answer) and takes the pictures once the monitor has read the
        /// speed (or the start failed, or <see cref="CaptureWait"/> ran out): for checking the pages of a running
        /// model on a PC nobody is watching.
        /// </summary>
        public string? StartModel { get; set; }
        bool startedModel;
        static readonly TimeSpan CaptureWait = TimeSpan.FromMinutes(40);
        static readonly TimeSpan SpeedWait = TimeSpan.FromMinutes(5);
        DateTime startedAt, readyAt;
        bool asked;
        readonly Timer captureTimer = new Timer { Interval = 2000 };
        /// <summary>Each second while a model starts: the elapsed time and step on Home (no redraw of the page).</summary>
        readonly Timer startTimer = new Timer { Interval = 1000 };

        public MainForm()
        {
            Ui.Init(this);
            Text = "GPUEnsemble";
            Icon = LoadIcon();
            BackColor = Ground;
            Font = Body;
            StartPosition = FormStartPosition.CenterScreen;
            Size = new Size(Px(1160), Px(800));
            MinimumSize = new Size(Px(780), Px(540));

            content.BackColor = Ground;
            content.Padding = new Padding(Px(34), Px(28), Px(34), Px(28));
            content.Resize += (s, e) => { if (page != Page.Log) refreshLater.Start(); };

            nav.Dock = DockStyle.Left;
            nav.Width = Px(220);
            nav.BackColor = Ui.Theme.Chrome;
            nav.FlowDirection = FlowDirection.TopDown;
            nav.WrapContents = false;
            nav.Padding = new Padding(Px(14), Px(20), Px(14), Px(14));
            nav.Paint += (s, e) => { using (var p = new Pen(Line)) e.Graphics.DrawLine(p, nav.Width - 1, 0, nav.Width - 1, nav.Height); };
            AddNav(Page.Home);
            AddNav(Page.Models);
            AddNav(Page.Link);
            AddNav(Page.Log);
            // The other language, named in itself, so that it can be found whichever language shows now.
            language.AutoSize = true;
            language.Margin = new Padding(Px(14), Px(18), 0, 0);
            language.LinkBehavior = LinkBehavior.HoverUnderline;
            language.LinkColor = Muted;
            language.ActiveLinkColor = Purple;
            language.UseMnemonic = false;
            language.TabStop = true;
            language.LinkClicked += (s, e) => SwitchLanguage();
            nav.Controls.Add(language);
            nav.Controls.Add(new Label { Text = "GPUEnsemble " + Version(), Font = Small, ForeColor = Muted, AutoSize = true,
                                         Margin = new Padding(Px(14), Px(6), 0, 0), UseMnemonic = false });

            var header = new Panel { Dock = DockStyle.Top, Height = Px(56), BackColor = Ui.Theme.Chrome, Padding = new Padding(Px(22), 0, Px(22), 0) };
            var brand = new FlowLayoutPanel { Dock = DockStyle.Left, AutoSize = true, WrapContents = false, BackColor = Ui.Theme.Chrome, Padding = new Padding(0, Px(16), 0, 0) };
            brand.Controls.Add(new Logo());
            var name = new Label { Text = "GPUEnsemble", Font = Brand, ForeColor = Ink, AutoSize = true, Margin = new Padding(0, Px(-2), 0, 0), UseMnemonic = false };
            brand.Controls.Add(name);
            summary.Dock = DockStyle.Right;
            summary.AutoSize = false;
            summary.Width = Px(420);
            summary.TextAlign = ContentAlignment.MiddleRight;
            summary.Font = Small;
            summary.ForeColor = Muted;
            summary.UseMnemonic = false;
            header.Controls.Add(summary);
            header.Controls.Add(brand);

            // Docked last to first: the page fills what the header, its line and the menu leave.
            Controls.Add(content);
            Controls.Add(nav);
            Controls.Add(new GradientLine());
            Controls.Add(header);

            logBox.Multiline = true;
            logBox.ReadOnly = true;
            logBox.ScrollBars = ScrollBars.Both;
            logBox.WordWrap = false;
            logBox.Font = Mono;
            logBox.BackColor = Surface;
            logBox.ForeColor = Ink;
            logBox.BorderStyle = BorderStyle.None;
            logBox.Dock = DockStyle.Fill;
            DarkScrollBars(logBox);
            DarkScrollBars(content);

            trayChat = new ToolStripMenuItem("", null, (s, e) => OpenChat());
            trayStartStop = new ToolStripMenuItem("", null, (s, e) => { if (server.Running) server.Stop(); else StartHome(); });
            trayOpen = new ToolStripMenuItem("", null, (s, e) => ShowWindow());
            trayExit = new ToolStripMenuItem("", null, (s, e) => ExitApp());
            trayMenu = new ContextMenuStrip();
            trayMenu.Items.Add(trayStatus);
            trayMenu.Items.Add(new ToolStripSeparator());
            trayMenu.Items.Add(trayChat);
            trayMenu.Items.Add(trayOpen);
            trayMenu.Items.Add(trayStartStop);
            trayMenu.Items.Add(new ToolStripSeparator());
            trayMenu.Items.Add(trayExit);
            tray.Icon = Icon;
            tray.Text = "GPUEnsemble";
            tray.ContextMenuStrip = trayMenu;
            Relabel();
            tray.Visible = true;
            tray.DoubleClick += (s, e) => ShowWindow();

            refreshLater.Tick += (s, e) => { refreshLater.Stop(); Render(); };
            foreach (var svc in new Service[] { server, worker })
            {
                svc.Changed += () => OnUi(Changed);
                svc.Progressed += () => OnUi(Progressed);
                svc.LogLine += line => OnUi(() => AppendLog(line));
            }
            server.Changed += () =>
            {
                // A model that just downloaded, or a server that stopped, changes what the pages show.
                if (!server.Running) OnUi(() => ReadState());
                OnUi(() =>
                {
                    if (server.State == RunState.Ready) monitor.Start();
                    else if (!server.Running) monitor.Stop();
                });
            };
            // A reading changes only the parts that show it, as a download's progress does.
            monitor.Updated += () => OnUi(() => { if (page != Page.Log) foreach (var update in live.ToArray()) update(); });
            captureTimer.Tick += (s, e) => CaptureWhenRunning();
            startTimer.Tick += (s, e) =>
            {
                if ((server.State == RunState.Starting || (reading && state == null)) && page != Page.Log)
                    foreach (var update in live.ToArray()) update();
            };
            startTimer.Start();

            worker.Changed += () => OnUi(() =>
            {
                // Auto role: the lending stopped so that a model can run here.
                if (!worker.Running && afterLending != null)
                {
                    var id = afterLending.Length > 0 ? afterLending : null;
                    afterLending = null;
                    Later(() => { if (!server.Running && !worker.Running && !exiting) StartServer(id); });
                }
                // The lending stopped to start again with new settings (RestartLending): start it once it has ended,
                // a moment later so that its ports are free again.
                else if (!worker.Running && restartLending)
                {
                    restartLending = false;
                    Later(() => { if (!server.Running && !worker.Running && Lends && !exiting) worker.Start(); });
                }
                // A setting changed while another PC used the GPUs (say "lend RAM too"): it applies once that PC is done.
                else if (worker.Stale && !worker.InUse && afterLending == null)
                    RestartLending();
            });
            server.Changed += () => OnUi(() =>
            {
                // Auto role: when the model here ends, the GPUs are lent again.
                if (!server.Running && Lends && !exiting && CaptureTo == null && Engine.StateFile == null)
                    Later(() => { if (!server.Running && !worker.Running && Lends && !exiting) worker.Start(); });
            });
            later.Tick += (s, e) => { later.Stop(); var a = laterAction; laterAction = null; a?.Invoke(); };
            lookAgain.Tick += (s, e) => { if (Visible && !server.Running && !LendOnly && pull?.Running != true && !reading) ReadState(teamOnly: false, quiet: true); };
            Load += (s, e) => Startup();
        }

        /// <summary>Once, when the window first shows or (with --tray) when the app starts hidden.</summary>
        void Startup()
        {
            if (started) return;
            started = true;
            Show(Page.Home);
            // Auto or lend: lend the GPUs from the start, so that other PCs find this one without anyone pressing a button.
            if (Lends && CaptureTo == null && StartModel == null && Engine.StateFile == null) worker.Start();
            ReadState();
            UpdateCatalog();
            lookAgain.Start();
        }

        protected override void SetVisibleCore(bool value)
        {
            if (StartHidden && !started && value)
            {
                // Hidden at the start: the window is made (for the icon's menu and the pages) but not shown.
                if (!IsHandleCreated) CreateHandle();
                value = false;
                BeginInvoke(new Action(Startup));
            }
            base.SetVisibleCore(value);
        }

        /// <summary>Runs <paramref name="action"/> in a moment: a stopped program needs that long to give its GPUs back.</summary>
        void Later(Action action)
        {
            laterAction = action;
            later.Stop();
            later.Start();
        }

        static Icon LoadIcon()
        {
            try { return Icon.ExtractAssociatedIcon(Application.ExecutablePath) ?? SystemIcons.Application; }
            catch (ArgumentException) { return SystemIcons.Application; }
        }

        /// <summary>The time a download has left, as the engine estimates it in whole minutes.</summary>
        static string TimeLeft(int minutes) => minutes <= 0 ? T("残り 1 分足らず", "under a minute left")
            : T($"残り約 {minutes} 分", $"about {minutes} min left");

        /// <summary>The app's version (the same as the engine's in a release zip).</summary>
        static string Version()
        {
            var v = typeof(MainForm).Assembly.GetName().Version;
            return v == null ? "" : $"{v.Major}.{v.Minor}.{v.Build}";
        }

        static string NavText(Page p) => p switch
        {
            Page.Home => T("ホーム", "Home"),
            Page.Models => T("モデル", "Models"),
            Page.Link => T("つながる PC", "Other PCs"),
            _ => T("ログ", "Log"),
        };

        /// <summary>The texts and fonts made once with the window, in the language that shows now.</summary>
        void Relabel()
        {
            Font = Body;
            summary.Font = Small;
            foreach (var kv in navItems)
            {
                kv.Value.Text = NavText(kv.Key);
                kv.Value.AccessibleName = kv.Value.Text;
                kv.Value.Invalidate();
            }
            language.Font = Small;
            language.Text = Japanese ? "English" : "日本語";
            language.AccessibleName = T("表示の言語を英語にする", "Show the window in Japanese");
            trayMenu.Font = Body;
            trayChat.Text = T("チャットを開く", "Open chat");
            trayOpen.Text = T("ウィンドウを開く", "Open window");
            trayExit.Text = T("終了", "Exit");
            UpdateTray();
            UpdateSummary();
        }

        /// <summary>Japanese to English or back, kept in data\app-settings.json for the next start.</summary>
        void SwitchLanguage()
        {
            SetLanguage(!Japanese);
            try { Settings.Language = Japanese ? "ja" : "en"; }
            catch (Exception e) when (e is System.IO.IOException || e is UnauthorizedAccessException) { }
            Relabel();
            Render();
        }

        void AddNav(Page p)
        {
            var item = new NavItem(NavText(p)) { Width = Px(190) };
            item.Click += (s, e) => Show(p);
            navItems[p] = item;
            nav.Controls.Add(item);
        }

        void OnUi(Action a)
        {
            if (IsDisposed || exiting) return;
            try { if (InvokeRequired) BeginInvoke(a); else a(); }
            catch (InvalidOperationException) { }
        }

        void Show(Page p)
        {
            page = p;
            foreach (var kv in navItems) kv.Value.Selected = kv.Key == p;
            Render();
        }

        /// <summary>
        /// The parts of the page that show download progress, each with how to bring itself up to date: a
        /// progress line changes only these, so the page is not rebuilt (and does not flicker) several times a second.
        /// </summary>
        readonly List<Action> live = new List<Action>();

        void Progressed()
        {
            UpdateTray();
            if (page == Page.Log) return;
            foreach (var update in live) update();
        }

        /// <summary>A bar and its text that follow a download.</summary>
        void LiveProgress(Control parent, Func<double> fraction, Func<string> text, int width, int height = 8)
        {
            var meter = new Meter(fraction(), DeepBlue, Purple, width, height);
            var label = Label(text(), Small, Muted);
            parent.Controls.Add(meter);
            parent.Controls.Add(label);
            live.Add(() =>
            {
                if (meter.IsDisposed) return;
                meter.Fraction = fraction();
                var t = text();
                if (label.Text != t) label.Text = t;
            });
        }

        void Changed()
        {
            UpdateTray();
            if (page != Page.Log) Render();
        }

        // --- engine ------------------------------------------------------------------------------

        /// <summary>Brings the list of models up to date in the background, then reads the state again.</summary>
        async void UpdateCatalog()
        {
            if (updatingCatalog) return;
            updatingCatalog = true;
            catalogRead = 0; catalogTotal = 0;
            if (page == Page.Models) Render();
            var log = await Engine.UpdateCatalog((done, total) => OnUi(() =>
            {
                catalogRead = done; catalogTotal = total;
                if (catalogNote != null && !catalogNote.IsDisposed) catalogNote.Text = CatalogNoteText();
            }));
            updatingCatalog = false;
            foreach (var line in log.Split('\n'))
                if (line.Trim().Length > 0) AppendLog("[catalog] " + line.TrimEnd());
            ReadState();
        }

        bool updatingCatalog, addingModel;

        /// <summary>
        /// Asks for a GGUF repository on Hugging Face (or a link to its page or one of its files) and puts
        /// that model on this PC's own list (<c>catalog --add</c>), so it can be downloaded and started like the others.
        /// </summary>
        async void AddModel()
        {
            if (addingModel) return;
            string source;
            using (var f = new Form
            {
                Text = T("モデルを追加", "Add a model"),
                FormBorderStyle = FormBorderStyle.FixedDialog,
                StartPosition = FormStartPosition.CenterParent,
                MinimizeBox = false,
                MaximizeBox = false,
                ShowInTaskbar = false,
                AutoSize = true,
                AutoSizeMode = AutoSizeMode.GrowAndShrink,
                BackColor = Surface,
                Font = Body,
                Padding = new Padding(Px(16)),
            })
            {
                var col = Column(0);
                col.Controls.Add(Wrap(T("Hugging Face にある GGUF のリポジトリ名（例: JonathanColetti/Qwen3.8-27B-Uncensored-GGUF）か、そのページやファイルのリンクを入れてください。" +
                                        "ファイルのリンクならその量子化を、リポジトリだけなら Q4_K_M を使います。この PC の一覧にだけ加わり、手で確かめたモデルではありません。",
                                        "Enter a GGUF repository on Hugging Face (owner/name, e.g. JonathanColetti/Qwen3.8-27B-Uncensored-GGUF), or a link to its page or to one of its files. " +
                                        "A file link takes that quantization; a repository alone takes Q4_K_M. Only this PC's list gets it, and it is not a checked model."),
                                      Px(520), Small, Muted));
                var box = new TextBox { Width = Px(520), Font = Body, Margin = new Padding(0, Px(8), 0, Px(10)), BackColor = Ui.Theme.Ground, ForeColor = Ink };
                col.Controls.Add(box);
                // A .gguf that is on this PC already (downloaded with another program): it is used where it is
                col.Controls.Add(Wrap(T("この PC にある .gguf ファイル（LM Studio などでダウンロードしたもの）も追加できます。ファイルは今の場所のまま使い、コピーもダウンロードもしません。",
                                        "A .gguf file that is on this PC already (downloaded with LM Studio and the like) can be added too. It is used where it is: nothing is copied or downloaded."),
                                      Px(520), Small, Muted));
                var pick = DialogButton(T("ファイルを選ぶ…", "Choose a file…"), DialogResult.None);
                pick.Click += (s2, e2) =>
                {
                    using (var open = new OpenFileDialog { Filter = "GGUF (*.gguf)|*.gguf", CheckFileExists = true,
                                                           Title = T("モデルのファイルを選ぶ", "Choose the model file") })
                        if (open.ShowDialog(f) == DialogResult.OK) box.Text = open.FileName;
                };
                var ok = DialogButton(T("追加", "Add"), DialogResult.OK);
                var cancel = DialogButton(T("やめる", "Cancel"), DialogResult.Cancel);
                col.Controls.Add(Row(ok, pick, cancel));
                f.Controls.Add(col);
                f.AcceptButton = ok;
                f.CancelButton = cancel;
                f.HandleCreated += (s2, e2) => DarkTitleBar(f);
                if (f.ShowDialog(this) != DialogResult.OK) return;
                source = box.Text.Trim();
            }
            if (source.Length == 0) return;
            addingModel = true;
            AppendLog("[catalog] add " + source);
            if (page == Page.Models) Render();
            var r = await Engine.Catalog("--add", source);
            addingModel = false;
            foreach (var line in r.Output.Split('\n'))
                if (line.Trim().Length > 0) AppendLog("[catalog] " + line.TrimEnd());
            if (r.Ok) ReadState();
            else if (page == Page.Models) Render();
            var again = r.Ok && r.Output.TrimStart().StartsWith("already ", StringComparison.Ordinal);
            MessageBox.Show(this, (again ? T("すでに一覧にあります。読み直しました。", "It was on the list already. It was read again.")
                                   : r.Ok ? T("一覧に追加しました。", "Added to the list.") : T("追加できませんでした。", "Could not add it.")) +
                                  // (what the command line said only when it failed: its lines are English, and when it
                                  // worked they end with a command to type, which the app's 起動 button stands for)
                                  (r.Ok ? "" : "\n\n" + r.Output.Trim()),
                "GPUEnsemble", MessageBoxButtons.OK, r.Ok ? MessageBoxIcon.Information : MessageBoxIcon.Warning);
        }

        /// <summary>A plain dialog button in the theme's colors (a system button would stay light on a dark theme).</summary>
        static System.Windows.Forms.Button DialogButton(string text, DialogResult result)
        {
            var b = new System.Windows.Forms.Button { Text = text, DialogResult = result, AutoSize = true, FlatStyle = FlatStyle.Flat,
                                                      BackColor = Ui.Theme.Soft, ForeColor = Ink, Padding = new Padding(Px(8), Px(2), Px(8), Px(2)) };
            b.FlatAppearance.BorderColor = Line2;
            return b;
        }

        /// <summary>Takes a model the user added off this PC's list (<c>catalog --remove</c>); its downloaded file stays.</summary>
        async void RemoveModel(string id, string name)
        {
            var go = MessageBox.Show(this, T($"{name} をこの PC の一覧から外しますか？ダウンロード済みのファイルは消しません。",
                                            $"Take {name} off this PC's list? A downloaded file is kept."),
                "GPUEnsemble", MessageBoxButtons.YesNo, MessageBoxIcon.Question);
            if (go != DialogResult.Yes) return;
            var r = await Engine.Catalog("--remove", id);
            foreach (var line in r.Output.Split('\n'))
                if (line.Trim().Length > 0) AppendLog("[catalog] " + line.TrimEnd());
            // The row goes at once: reading the state again takes 5-15 s, and the link could be pressed again meanwhile.
            if (r.Ok) { removedIds.Add(id); if (page == Page.Models) Render(); }
            ReadState();
        }
        /// <summary>Models taken off the list since the state was read (<see cref="RemoveModel"/>): not shown any more.</summary>
        readonly HashSet<string> removedIds = new HashSet<string>();
        bool deletingModel;

        /// <summary>Deletes a downloaded model's files (<c>models --delete</c>) after asking; not while a model runs.</summary>
        async void DeleteModel(string id, string name, double gib)
        {
            var shared = state != null && OnNetwork(state.ModelsDir);
            var go = MessageBox.Show(this, T($"{name} のファイル（約 {gib:0.#} GB）をこの PC から削除しますか？もう一度使うときはダウンロードし直します。"
                                             + (shared ? "\n\n保存先はほかの PC と共有しているフォルダです。ほかの PC からも使えなくなります。" : ""),
                                             $"Delete the files of {name} (about {gib:0.#} GB) from this PC? Using it again downloads it again."
                                             + (shared ? "\n\nThe models folder is shared with other PCs: they lose it too." : "")),
                "GPUEnsemble", MessageBoxButtons.YesNo, MessageBoxIcon.Warning, MessageBoxDefaultButton.Button2);
            if (go != DialogResult.Yes) return;
            deletingModel = true;
            if (page == Page.Models) Render();
            AppendLog("[models] delete " + id);
            var r = await Engine.DeleteModel(id);
            deletingModel = false;
            foreach (var line in r.Output.Split('\n'))
                if (line.Trim().Length > 0) AppendLog("[models] " + line.TrimEnd());
            if (!r.Ok)
                MessageBox.Show(this, T("削除できませんでした。モデルを動かしている（または別の PC に貸している）間は消せません。", "Could not delete it. A model that runs (here or for another PC) cannot be deleted.")
                                      + "\n\n" + r.Output.Trim(), "GPUEnsemble", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            else if (state != null)
            {
                // The row shows 「ダウンロード」 at once: until the state is read again (5-15 s) it still said
                // 「ダウンロード済み」 with the delete link, as if nothing had happened (the laptop, 2026-12-15).
                foreach (var m in state.Models)
                    if (State.Str(m, "id") == id) m["downloaded"] = false;
                if (page == Page.Models || page == Page.Home) Render();
            }
            ReadState();
        }

        int catalogRead, catalogTotal;
        Label? catalogNote;

        string CatalogNoteText()
        {
            if (catalogTotal <= 0) return T("新しいモデルを Hugging Face で探しています…", "Looking for new models on Hugging Face...");
            return T($"モデルのファイルを読んでいます… {catalogRead}/{catalogTotal}（初回は数分かかります。ほかの操作はできます）",
                     $"Reading the models' files... {catalogRead}/{catalogTotal} (a few minutes the first time; the app can be used meanwhile)");
        }

        /// <summary>A reading was asked for while one ran: the choices changed meanwhile (the team chosen by hand), so
        /// another follows it.</summary>
        bool readAgain;
        /// <summary>What is to be read again is only the team chosen by hand (no other change was asked meanwhile).</summary>
        bool teamOnlyAgain;

        void ReadState() => ReadState(teamOnly: false);

        /// <summary>After a change of a role or a model of the team chosen by hand: only the team is checked again
        /// (<c>team-check</c>, about a second), not the whole state (30 s and more on the E5).</summary>
        void ReadTeam() => ReadState(teamOnly: true);

        /// <summary>The reading that runs is the look every 2 minutes, not one asked for: the page stays as it is
        /// (the GPU cards' role and model lists stay usable, no 「調べています」 line), as nothing was changed. On the
        /// E5 (2026-12-15) each such look greyed the lists for about 23 s and moved the page by a line.</summary>
        bool quietReading;

        /// <summary>A reading the user is waiting for runs (not only the look every 2 minutes).</summary>
        bool ReadingAsked => reading && (!quietReading || readAgain);

        async void ReadState(bool teamOnly, bool quiet = false)
        {
            if (reading)
            {
                teamOnlyAgain = readAgain ? teamOnlyAgain && teamOnly : teamOnly;
                var wasQuiet = !ReadingAsked;
                readAgain = true;
                if (wasQuiet && page != Page.Log) Render();  // now the user waits for it: show it as the asked reading
                return;
            }
            reading = true;
            readingSince = DateTime.UtcNow;
            quietReading = quiet;
            readAgain = false;
            if (page != Page.Log && !quiet) Render();
            StateResult? r = null;
            if (teamOnly && state != null && Settings.HandTeam)
            {
                var asked = state;
                var (team, log) = await Engine.CheckTeam(askOtherPcs: !LendOnly);
                if (team != null) r = StateResult.WithTeam(asked, team, log);
                else if (log.Trim().Length > 0) AppendLog("[team-check] " + log.Trim().Replace("\n", " "));
            }
            var streamed = r == null;
            if (r == null) r = await Engine.ReadState(askOtherPcs: !LendOnly,
                onLine: line => { if (line.Trim().Length > 0) OnUi(() => AppendLog("[state] " + line.TrimEnd())); });
            reading = false;
            quietReading = false;
            if (readAgain)
            {
                // what was read is already out of date: show it only if there is nothing yet, and read again
                readAgain = false;
                // (only the team changed meanwhile: the rest of it is new, and the team is checked again on it)
                if (r.State != null && (state == null || teamOnlyAgain)) { state = r.State; Settings.ConcertoOffered = state.Concerto; Settings.FortissimoOffered = state.Fortissimo; }
                ReadState(teamOnly: teamOnlyAgain);
                return;
            }
            if (r.State != null)
            {
                state = r.State; readError = ""; Settings.ConcertoOffered = state.Concerto; Settings.FortissimoOffered = state.Fortissimo; AfterStateForTeam();
                removedIds.Clear();  // (this state was read after the last change: it no longer lists them)
                // The lending may have started before this version's offer was known (the first run, or another
                // version than last time): it starts again with "lend RAM too" as it now applies.
                if (worker.Stale && !worker.InUse && afterLending == null) RestartLending();
            }
            else readError = r.Log.Trim();
            // (the engine's lines were shown as they came: only a team check's are left, or why the reading failed)
            if (!streamed)
                foreach (var line in r.Log.Split('\n'))
                    if (line.Trim().Length > 0) AppendLog("[state] " + line.TrimEnd());
            else if (r.State == null)
                AppendLog("[state] " + r.Log.Split('\n')[0].TrimEnd());
            UpdateSummary();
            UpdateTray();
            if (page != Page.Log) Render();
            if (StartModel != null && !startedModel && state != null)
            {
                startedModel = true;
                startedAt = DateTime.UtcNow;
                StartServer(StartModel);
                if (CaptureTo != null) captureTimer.Start();
            }
            else if (CaptureTo != null && !startedModel) CapturePages(CaptureTo);
        }

        /// <summary>Takes the pictures of <c>--capture</c> with <c>--start-model</c> when there is a running model to show.</summary>
        void CaptureWhenRunning()
        {
            if (CaptureTo == null) { captureTimer.Stop(); return; }
            var ready = server.State == RunState.Ready;
            if (ready && readyAt == default(DateTime)) readyAt = DateTime.UtcNow;
            var m = monitor.Last;
            // The monitor counts from the end of the warm-up: a question sent before that would not count.
            if (ready && !asked && m != null && State.Flag(m, "ready")) { asked = true; AskOnce(server.ChatUrl); }
            var speed = ready && m != null && m.TryGetValue("speed", out var v) && v != null && !State.Flag(m, "busy");
            var gaveUp = (ready && DateTime.UtcNow - readyAt > SpeedWait) || DateTime.UtcNow - startedAt > CaptureWait;
            if (!speed && !gaveUp && server.Running) return;
            captureTimer.Stop();
            if (page != Page.Home) Show(Page.Home);
            CapturePages(CaptureTo);
        }

        /// <summary>One short question to the running model, so that the monitor has an answer to time.</summary>
        void AskOnce(string chatUrl)
        {
            const string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 30.\"}],\"max_tokens\":64}";
            var client = new System.Net.WebClient();
            client.Headers[System.Net.HttpRequestHeader.ContentType] = "application/json";
            client.UploadStringCompleted += (s, e) =>
            {
                AppendLog(e.Error == null ? "[capture] the model answered the test question" : "[capture] test question failed: " + e.Error.Message);
                client.Dispose();
            };
            try { client.UploadStringAsync(new Uri(new Uri(chatUrl), "v1/chat/completions"), "POST", body); }
            catch (Exception ex) { AppendLog("[capture] test question failed: " + ex.Message); client.Dispose(); }
        }

        async void CapturePages(string folder)
        {
            CaptureTo = null;
            System.IO.Directory.CreateDirectory(folder);
            TopMost = true;  // the pictures come from the screen: nothing may cover the window
            // A saved state (--state) may hold many PCs, and a running model's home page is long: a tall window shows all of it.
            if (Engine.StateFile != null || startedModel)
            {
                var screen = Screen.FromControl(this).WorkingArea;
                WindowState = FormWindowState.Normal;
                Top = screen.Top;  // all of the taller window on the screen
                Height = Math.Min(Px(1900), screen.Height);
            }
            foreach (Page p in Enum.GetValues(typeof(Page)))
            {
                Show(p);
                Refresh();
                await System.Threading.Tasks.Task.Delay(1500);
                Refresh();
                // What is on the screen, as the user sees it (DrawToBitmap paints each control apart and
                // misses faults that only show on the screen); the drawing when the window is not visible.
                Bitmap bmp;
                try
                {
                    Activate();
                    var area = Rectangle.Intersect(VisibleBounds(), Screen.FromControl(this).Bounds);
                    bmp = new Bitmap(area.Width, area.Height);
                    using (var g = Graphics.FromImage(bmp)) g.CopyFromScreen(area.Location, Point.Empty, area.Size);
                }
                catch (Exception)
                {
                    bmp = new Bitmap(Width, Height);
                    DrawToBitmap(bmp, new Rectangle(0, 0, Width, Height));
                }
                using (bmp)
                    bmp.Save(System.IO.Path.Combine(folder, $"{(int)p + 1}-{p.ToString().ToLowerInvariant()}.png"), System.Drawing.Imaging.ImageFormat.Png);
                // The whole page too, drawn by its own controls: a page longer than the screen (Home with its notes
                // and cards, a long list of models) is cut off in the picture from the screen.
                if (p != Page.Log && content.Controls.Count == 1 && content.Controls[0].Width > 0 && content.Controls[0].Height > 0)
                {
                    var whole = content.Controls[0];
                    try
                    {
                        using (var full = new Bitmap(whole.Width, whole.Height))
                        {
                            using (var g = Graphics.FromImage(full)) g.Clear(content.BackColor);
                            whole.DrawToBitmap(full, new Rectangle(0, 0, whole.Width, whole.Height));
                            full.Save(System.IO.Path.Combine(folder, $"{(int)p + 1}-{p.ToString().ToLowerInvariant()}-whole.png"), System.Drawing.Imaging.ImageFormat.Png);
                        }
                    }
                    catch (Exception) { }  // (a page too large for one bitmap: the picture from the screen is there)
                }
            }
            if (OpenPicker > 0) await CapturePicker(folder);
            ExitApp();
        }

        [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential)]
        struct RECT { public int Left, Top, Right, Bottom; }

        [System.Runtime.InteropServices.DllImport("dwmapi.dll")]
        static extern int DwmGetWindowAttribute(IntPtr hwnd, int attribute, out RECT value, int size);
        const int DWMWA_EXTENDED_FRAME_BOUNDS = 9;

        [System.Runtime.InteropServices.DllImport("dwmapi.dll")]
        static extern int DwmSetWindowAttribute(IntPtr hwnd, int attribute, ref int value, int size);
        const int DWMWA_USE_IMMERSIVE_DARK_MODE = 20;

        /// <summary>A dark theme gets Windows' dark title bar too (Windows 10 20H1 and later; older ones keep theirs).</summary>
        public static void DarkTitleBar(Form f)
        {
            if (!Ui.Theme.Dark) return;
            try { var on = 1; DwmSetWindowAttribute(f.Handle, DWMWA_USE_IMMERSIVE_DARK_MODE, ref on, sizeof(int)); }
            catch (Exception) { }  // no DWM: the title bar Windows draws
        }

        protected override void OnHandleCreated(EventArgs e)
        {
            base.OnHandleCreated(e);
            DarkTitleBar(this);
        }

        [System.Runtime.InteropServices.DllImport("uxtheme.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode)]
        static extern int SetWindowTheme(IntPtr hwnd, string app, string? idList);

        /// <summary>A dark theme gets Windows' dark scroll bars on a control that scrolls (Windows 10 1809 and later).</summary>
        static void DarkScrollBars(Control c)
        {
            if (!Ui.Theme.Dark) return;
            void Apply() { try { SetWindowTheme(c.Handle, "DarkMode_Explorer", null); } catch (Exception) { } }
            if (c.IsHandleCreated) Apply();
            c.HandleCreated += (s, e) => Apply();
        }

        /// <summary>
        /// The window as drawn on the screen. <see cref="Control.Bounds"/> also holds the resize border Windows 10
        /// keeps invisible, through which a picture of the screen shows what is behind the window.
        /// </summary>
        Rectangle VisibleBounds()
        {
            try
            {
                if (DwmGetWindowAttribute(Handle, DWMWA_EXTENDED_FRAME_BOUNDS, out var r, 16) == 0 && r.Right > r.Left && r.Bottom > r.Top)
                    return Rectangle.FromLTRB(r.Left, r.Top, r.Right, r.Bottom);
            }
            catch (Exception) { }  // no DWM: the bounds as the form knows them
            return Bounds;
        }

        void StartServer(string? modelId)
        {
            if (server.Running || afterLending != null) return;
            if (worker.Running)
            {
                if (role == "lend") return;
                if (worker.InUse)
                {
                    // Stopping the lending now would end the model of the PC that uses these GPUs.
                    heldBack = true;
                    Show(Page.Home);
                    return;
                }
                afterLending = modelId ?? "";
                worker.Stop();
                Show(Page.Home);
                return;
            }
            heldBack = false;
            server.ModelId = modelId;
            // (only for a model that reads pictures: --see makes llama.cpp run the model on this PC)
            var started = modelId != null ? state?.Model(modelId) : null;
            server.Sees = started != null && State.Flag(started, "vision");
            server.Start();
            Show(Page.Home);
        }

        void StartPull(string id)
        {
            if (pull != null && pull.Running) return;
            pull = new PullService(id);
            var thisPull = pull;
            var chosen = false;
            pull.Changed += () => OnUi(() =>
            {
                if (pull != null && !pull.Running)
                {
                    // A model downloaded from the Models page is the one the user wants: Home's Start runs it from
                    // now on, as after its Start button. Before, Home stayed on the recommended model and the
                    // download looked like the end of it (a viewer's report, 2026-12-17).
                    if (ReferenceEquals(pull, thisPull) && thisPull.Succeeded && !chosen)
                    {
                        chosen = true;
                        try { Settings.HomeModel = id == state?.Best ? null : id; }
                        catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
                    }
                    ReadState();
                }
                Changed();
            });
            pull.Progressed += () => OnUi(Progressed);
            pull.LogLine += line => OnUi(() => AppendLog(line));
            pull.Start();
        }

        void OpenChat()
        {
            // GPUEnsemble's own chat page in every mode: it keeps the chats on this PC (any model can open them
            // again), and in the conductor mode it shows who was asked and the drawings
            var url = server.ChatUrl + "chat";
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
            catch (Exception e) { MessageBox.Show(this, e.Message, "GPUEnsemble"); }
        }

        void AppendLog(string line)
        {
            if (logBox.IsDisposed) return;
            if (logBox.TextLength > 2_000_000) logBox.Text = logBox.Text.Substring(1_000_000);
            logBox.AppendText(line + Environment.NewLine);
        }

        void UpdateSummary()
        {
            if (state == null) { summary.Text = ""; return; }
            // (the cards the user left out are not counted: manual choice of GPUs)
            var gpus = state.Gpus.Where(GpuUsed).ToList();
            var pcs = gpus.Select(g => State.Str(g, "pc")).Distinct().Count();
            var vram = gpus.Sum(g => State.Num(g, "vram_gib"));
            summary.Text = gpus.Count == 0 ? T("GPU なし", "no GPU") :
                T($"GPU {gpus.Count} 枚 ・ PC {pcs} 台 ・ {Gib(vram)}", $"{gpus.Count} GPU{(gpus.Count > 1 ? "s" : "")} · {pcs} PC{(pcs > 1 ? "s" : "")} · {Gib(vram)}");
        }

        void UpdateTray()
        {
            string status;
            if (server.State == RunState.Ready) status = T($"{CurrentName()} が動いています", $"{CurrentName()} is running");
            else if (server.Running) status = T("起動しています…", "Starting…");
            else if (worker.InUse) status = T("ほかの PC に GPU を貸しています", "Lending GPUs to another PC");
            else if (worker.Running) status = role == "lend" ? T("GPU を貸せます", "Ready to lend GPUs")
                : T("止まっています（GPU は貸せます）", "Stopped (GPUs can be lent)");
            else status = T("止まっています", "Stopped");
            trayStatus.Text = status;
            var tip = "GPUEnsemble: " + status;
            tray.Text = tip.Length > 63 ? "GPUEnsemble" : tip;
            trayChat.Enabled = server.State == RunState.Ready;
            trayStartStop.Text = server.Running ? T("モデルを止める", "Stop the model")
                : HomeChosen && !Settings.Conductor && !Settings.Fortissimo ? T($"{CurrentName()} を起動", $"Start {CurrentName()}")
                : T("おすすめのモデルを起動", "Start the recommended model");
            trayStartStop.Enabled = server.Running || !Held;
        }

        /// <summary>The catalog id of the model running or starting, else the one Home's Start runs.</summary>
        string? CurrentId() => server.Running || server.State == RunState.Ready ? server.RunningModel ?? server.ModelId ?? HomeId() : HomeId();

        /// <summary>
        /// The model Home's Start runs: the one the user last started from the Models page (<see cref="Settings.HomeModel"/>)
        /// while it is in the list and fits here, else the recommended one.
        /// </summary>
        string? HomeId()
        {
            var chosen = Settings.HomeModel;
            var m = chosen != null ? state?.Model(chosen) : null;
            return m != null && State.Flag(m, "fits") ? chosen : state?.Best;
        }

        /// <summary>
        /// Why Home shows the recommended model although the user chose another one (<see cref="Settings.HomeModel"/>):
        /// it does not fit now, most often because a PC whose GPUs it needed was not found this time. Home went back
        /// to the recommended model without a word, which looked as if the choice were ignored (a viewer's report,
        /// 2026-12-17). Null when the choice runs, or there is none.
        /// </summary>
        string? LostChoiceText()
        {
            var chosen = Settings.HomeModel;
            if (chosen == null || state == null || HomeChosen) return null;
            var m = state.Model(chosen);
            if (m != null && State.Flag(m, "fits")) return null;
            var name = m != null ? State.Str(m, "name") : chosen;
            var why = m != null ? WhyNotFit(m) : T("いまのモデル一覧にありません。", "It is not on the model list now.");
            return T($"選んだ {name} はいまは動かせないので、おすすめのモデルを出しています。理由: {why.TrimEnd('。')}。ほかの PC の GPU を使うモデルなら、その PC が「つながる PC」に出ているか確かめてください。",
                     $"{name}, the model you chose, cannot run now, so the recommended model is shown. Why: {why.TrimEnd('.')}. If it needs another PC's GPUs, check that the PC shows on Other PCs.");
        }

        /// <summary>Home's Start runs a model the user chose, not the recommended one.</summary>
        bool HomeChosen => state != null && HomeId() is string h && h != state.Best;

        /// <summary>Home's (and the tray's) Start: the chosen model in the plain mode, else what the mode picks.</summary>
        void StartHome() => StartServer(HomeChosen && !Settings.Conductor && !Settings.Fortissimo ? HomeId() : null);

        /// <summary>A model started from the Models page: Home offers it from then on (the recommended one: back to that).</summary>
        void StartChosen(string id)
        {
            try { Settings.HomeModel = id == state?.Best ? null : id; }
            catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            StartServer(id);
        }

        /// <summary>Conductor mode: the running server's mode, else the one the start button uses.</summary>
        bool ConductorMode => server.Running || server.State == RunState.Ready ? server.Conductor : Settings.Conductor;

        /// <summary>Fortissimo mode: the running server's mode, else the one the start button uses.</summary>
        bool FortissimoMode => server.Running || server.State == RunState.Ready ? server.Fortissimo : Settings.Fortissimo;

        string CurrentName()
        {
            if (ConductorMode) return T("コンチェルトモード", "Concerto mode");
            // (Fortissimo picks its model at the start: until the engine names it, the mode is the name)
            if (FortissimoMode && server.RunningModel == null && server.ModelId == null) return T("フォルティッシモモード", "Fortissimo mode");
            var id = CurrentId();
            var m = id != null ? state?.Model(id) : null;
            return m != null ? State.Str(m, "name") : id ?? "";
        }

        // --- pages -------------------------------------------------------------------------------

        int Width0 => Math.Max(Px(340), content.ClientSize.Width - content.Padding.Horizontal - Px(24));

        [System.Runtime.InteropServices.DllImport("user32.dll")]
        static extern IntPtr SendMessage(IntPtr hWnd, int msg, IntPtr wParam, IntPtr lParam);
        const int WM_SETREDRAW = 0x000B;

        void Render()
        {
            live.Clear();
            // Nothing is drawn while the page is rebuilt, then it is drawn once: no half-built page shows.
            var freeze = content.IsHandleCreated && Visible;
            if (freeze) SendMessage(content.Handle, WM_SETREDRAW, IntPtr.Zero, IntPtr.Zero);
            try { RenderPage(); }
            finally
            {
                if (freeze)
                {
                    SendMessage(content.Handle, WM_SETREDRAW, (IntPtr)1, IntPtr.Zero);
                    content.Invalidate(true);
                }
            }
        }

        /// <summary>The page drawn last, to tell a new page from the same one drawn again.</summary>
        Page? renderedPage;

        void RenderPage()
        {
            content.SuspendLayout();
            // The same page keeps where it was scrolled to; another page starts at the top. (The Models page's
            // scroll position was carried to Home, and the new page, placed while the panel was still scrolled,
            // stood that far down: a large empty area above Home, the E5, 2026-12-15.)
            var scroll = page == renderedPage ? content.AutoScrollPosition : Point.Empty;
            renderedPage = page;
            // The log box lives on across pages: take it out before its card is thrown away with the page.
            logBox.Parent?.Controls.Remove(logBox);
            foreach (Control c in content.Controls.Cast<Control>().ToArray())
                c.Dispose();
            content.Controls.Clear();
            content.AutoScrollPosition = Point.Empty;  // the new page is placed from the top, then scrolled back
            if (page == Page.Log)
            {
                var box = Card();
                box.Dock = DockStyle.Fill;
                box.AutoSize = false;
                box.Controls.Add(logBox);
                logBox.Dock = DockStyle.None;
                logBox.Margin = new Padding(0);
                logBox.Size = new Size(content.ClientSize.Width - content.Padding.Horizontal - Px(50), content.ClientSize.Height - content.Padding.Vertical - Px(44));
                content.Controls.Add(box);
                content.ResumeLayout();
                return;
            }
            var col = Column(0);
            col.Location = new Point(content.Padding.Left, content.Padding.Top);
            switch (page)
            {
                case Page.Home: HomePage(col); break;
                case Page.Models: ModelsPage(col); break;
                case Page.Link: LinkPage(col); break;
            }
            content.Controls.Add(col);
            Solidify(col);
            content.ResumeLayout();
            content.AutoScrollPosition = new Point(-scroll.X, -scroll.Y);
        }

        /// <summary>
        /// Gives every see-through panel, row and label of a page the solid color of what it stands on. A
        /// see-through panel does not paint its own area, so pixels left there from before (text that moved when
        /// the page was laid out or scrolled) stayed visible around the buttons until something repainted them.
        /// </summary>
        static void Solidify(Control c)
        {
            foreach (Control child in c.Controls)
            {
                if (!(child is Card) && !(child is Pill) && child.BackColor.A < 255) child.BackColor = Behind(child);
                Solidify(child);
            }
            if (!(c is Card) && c.BackColor.A < 255) c.BackColor = Behind(c);
        }

        static void Heading(Control col, string text) =>
            col.Controls.Add(new Label { Text = text, Font = H1, ForeColor = Ink, AutoSize = true, Margin = new Padding(0, 0, 0, Px(18)), UseMnemonic = false });

        static void Section(Control col, string text) =>
            col.Controls.Add(new Label { Text = text, Font = H2, ForeColor = Ink, AutoSize = true, Margin = new Padding(0, Px(14), 0, Px(10)), UseMnemonic = false });

        void Reading(Control col)
        {
            // Only before the first reading: a reading again (every 2 minutes, or 「もう一度調べる」) shows on that
            // button instead, so the page does not move up and down by a line each time (the E5, 2026-12-15).
            if (reading && state == null)
            {
                var line = Wrap(FirstReadingText(), Width0, Body, Muted);
                col.Controls.Add(line);
                live.Add(() =>
                {
                    if (line.IsDisposed) return;
                    var t = FirstReadingText();
                    if (line.Text != t) line.Text = t;
                });
            }
            else if (state == null && readError.Length > 0)
            {
                var card = Card(Notice, NoticeLine);
                card.Controls.Add(Label(T("エンジンを動かせませんでした", "The engine did not run"), Bold));
                card.Controls.Add(Wrap(readError, Width0 - Px(44), Small, Muted));
                card.Controls.Add(Row(Button(T("もう一度", "Try again"), false, (s, e) => ReadState())));
                col.Controls.Add(card);
            }
        }

        /// <summary>
        /// The first reading's line, with the seconds it has taken. It can take minutes (another PC that answers
        /// slowly, many models to plan on an old CPU), and a line that never changed looked like a hung app (a
        /// viewer's report, 2026-12-17: 「止まっています」「この PC とつながる PC を調べています」 after a restart).
        /// </summary>
        string FirstReadingText()
        {
            var secs = (int)(DateTime.UtcNow - readingSince).TotalSeconds;
            var text = T($"この PC とつながる PC を調べています…（{secs} 秒）", $"Looking at this PC and the PCs it can use… ({secs} s)");
            if (secs >= 30)
                text += T("\nほかの PC の返事や、モデルごとの見積もりに時間がかかっています。5 分たっても終わらないときは打ち切って理由を出します。途中経過は「ログ」に出ています。",
                          "\nOther PCs' answers or the estimates for each model take a while. If it is not done in 5 minutes it stops and says why. The Log page shows how far it got.");
            return text;
        }

        /// <summary>「もう一度調べる」, or 「調べています…」 (not pressable) while a reading runs: same place, same size.</summary>
        Control LookAgainButton()
        {
            var b = Button(ReadingAsked ? T("調べています…", "Looking…") : T("もう一度調べる", "Look again"), false, (s, e) => ReadState());
            b.Enabled = !ReadingAsked;
            return b;
        }

        /// <summary>
        /// How the GPUs line up with a model's split. <c>Stage[k]</c> is the card in <c>state.Gpus</c> that holds
        /// stage k (cards with the same name are taken in turn), <c>Order</c> the cards as the split goes from the
        /// first layer to the last, then the cards it leaves out, and a card's color is its place in that order:
        /// the bar, its legend, the GPU cards and the worker dots all read the same way, left to right.
        /// </summary>
        sealed class GpuMap
        {
            /// <summary>Above this many GPUs the pages group them by PC: one color and one row per PC.</summary>
            public const int ManyGpus = 8;

            public readonly List<int> Stage = new List<int>();
            public readonly List<int> Order = new List<int>();
            /// <summary>The PCs in the order of the split, then the others: each with its cards in <c>Order</c>.</summary>
            public readonly List<(string pc, List<int> gpus)> Pcs = new List<(string, List<int>)>();
            public readonly bool Many;
            readonly List<Dictionary<string, object>> gpus;
            readonly Dictionary<int, int> place = new Dictionary<int, int>();
            readonly Dictionary<string, int> pcPlace = new Dictionary<string, int>();

            public GpuMap(State? state, IEnumerable<Dictionary<string, object>> stages)
            {
                gpus = state != null ? state.Gpus.ToList() : new List<Dictionary<string, object>>();
                Many = gpus.Count > ManyGpus;
                var taken = new HashSet<int>();
                var list = stages.ToList();
                foreach (var s in list)
                {
                    var name = State.Str(s, "gpu");
                    var i = -1;
                    for (int j = 0; j < gpus.Count && i < 0; j++)
                        if (!taken.Contains(j) && State.Str(gpus[j], "name") == name) i = j;
                    if (i >= 0) taken.Add(i);
                    Stage.Add(i);
                }
                // Cards with layers first, in the order of their layers; then the rest as listed.
                foreach (var k in Enumerable.Range(0, list.Count).Where(k => Stage[k] >= 0 && HasLayers(list[k])).OrderBy(k => State.Num(list[k], "first")))
                    Add(Stage[k]);
                for (int j = 0; j < gpus.Count; j++) Add(j);
            }

            void Add(int i)
            {
                if (place.ContainsKey(i)) return;
                place[i] = Order.Count;
                Order.Add(i);
                var pc = Pc(i);
                if (!pcPlace.ContainsKey(pc))
                {
                    pcPlace[pc] = Pcs.Count;
                    Pcs.Add((pc, new List<int>()));
                }
                Pcs[pcPlace[pc]].gpus.Add(i);
            }

            public string Pc(int gpu) => gpu >= 0 && gpu < gpus.Count ? State.Str(gpus[gpu], "pc") : "";

            public Color PcColor(string pc) => pcPlace.TryGetValue(pc, out var c) ? Ui.GpuColor(c) : Ui.Idle;

            public Color Color(int gpu)
            {
                if (gpu < 0 || !place.TryGetValue(gpu, out var c)) return Ui.Idle;
                return Many ? PcColor(Pc(gpu)) : Ui.GpuColor(c);
            }
        }

        /// <summary>A PC's name as the pages show it: the engine calls the PC the app runs on "this PC".</summary>
        static string PcName(string pc) => pc == "this PC" ? T("この PC", "This PC") : pc;

        static bool HasLayers(Dictionary<string, object> s) => s.TryGetValue("first", out var f) && f != null;

        static IEnumerable<Dictionary<string, object>> Stages(Dictionary<string, object>? m) =>
            m != null && m.TryGetValue("stages", out var v) && v is object[] a ? a.OfType<Dictionary<string, object>>() : Enumerable.Empty<Dictionary<string, object>>();

        void HomePage(FlowLayoutPanel col)
        {
            Heading(col, T("ホーム", "Home"));
            var w = Width0;
            if (role.Length == 0 && Engine.StateFile == null) RoleQuestion(col, w);
            if (state?.Latest != null) NewVersion(col, w, state.Latest);
            var card = Card();
            card.MinimumSize = new Size(w, 0);
            card.MaximumSize = new Size(w, 0);
            var id = CurrentId();
            var conducting = ConductorMode;
            var model = id != null && !conducting ? state?.Model(id) : null;
            var inner = w - Px(48);

            switch (server.State)
            {
                case RunState.Ready:
                    card.Controls.Add(Status(T("動いています", "Running"), Good));
                    card.Controls.Add(Label(CurrentName(), Big));
                    if (model != null) LiveSpeed(card, model);
                    LiveText(card, conducting ? (Func<(string, bool)>)TeamNowText : MonitorText, inner, Body, Ink);
                    if (server.Boosted)
                        card.Controls.Add(Label(T("ブースト: オン（GPU のクロックを固定しています）", "Boost: on (the GPUs' clocks are locked)"), Small, Gold));
                    else if (server.BoostNote.Length > 0)
                        card.Controls.Add(Wrap(T("ブーストはかかっていません: ", "Boost is not on: ") + server.BoostNote, inner, Small, Muted));
                    if (server.Context != null)
                        card.Controls.Add(Label(T($"コンテキスト: {server.Context:N0} トークン", $"Context: {server.Context:N0} tokens"), Small, Muted));
                    if (server.OwnEngine)
                        card.Controls.Add(Label(T("エンジン: Legato エンジン（ベータ）", "Engine: Legato engine (beta)"), Small, Muted));
                    else if (server.OwnEngineFellBack != null)
                    {
                        // (the switch to llama.cpp was said in the log only)
                        var why = CauseText(server.OwnEngineFellBack);
                        card.Controls.Add(Wrap(T("エンジン: llama.cpp（Legato エンジンは起動できなかったので切り替えました）", "Engine: llama.cpp (the Legato engine did not start, so llama.cpp took over)")
                                               + (why != null ? " " + why : ""), inner, Small, Muted));
                    }
                    // (whether the model reads pictures, and where its reader runs, was said in the log only)
                    if (server.Pictures == "gpu")
                        card.Controls.Add(Label(T("画像: 読めます（チャット画面で添付します）", "Pictures: on (attach them in the chat page)"), Small, Muted));
                    else if (server.Pictures == "cpu")
                        card.Controls.Add(Wrap(T("画像: 読めます（チャット画面で添付します）。GPU のメモリをモデルに使うため、画像を読む部品は CPU で動かしています。答える速さはそのままで、画像を 1 枚読むのに十数秒ほどかかります（CPU の速さによります）。",
                                                 "Pictures: on (attach them in the chat page). The picture reader runs on the CPU so that the model keeps the GPU's memory: answers keep their speed, and each picture takes some 15 s to read (it depends on the CPU)."),
                                               inner, Small, Muted));
                    else if (server.Pictures == "none")
                        card.Controls.Add(Wrap(T("画像: 読めません。画像を読む部品を用意できなかったので、画像なしで起動しました（理由はログにあります）。",
                                                 "Pictures: off. The picture reader could not be had, so the model started without it (the log says why)."),
                                               inner, Small, Muted));
                    var chatAt = server.ChatUrl + "chat";
                    card.Controls.Add(Label(T($"チャット: {chatAt}　API: {server.ChatUrl}v1", $"Chat: {chatAt}   API: {server.ChatUrl}v1"), Small, Muted));
                    card.Controls.Add(Row(
                        Button(T("チャットを開く", "Open chat"), true, (s, e) => OpenChat()),
                        Button(T("停止", "Stop"), false, (s, e) => server.Stop())));
                    break;
                case RunState.Starting:
                case RunState.Downloading:
                    card.Controls.Add(Status(server.State == RunState.Downloading ? T("ダウンロードしています", "Downloading") : T("起動しています", "Starting"), DeepBlue));
                    card.Controls.Add(Label(CurrentName(), Big));
                    if (server.State == RunState.Downloading)
                    {
                        LiveProgress(card, () => server.Total > 0 ? server.Done / server.Total : 0,
                            () => T($"{server.Done:0.0} / {server.Total:0.0} GB　{TimeLeft(server.MinutesLeft)}", $"{server.Done:0.0} / {server.Total:0.0} GB, {TimeLeft(server.MinutesLeft)}"), inner, 10);
                    }
                    else
                        StartingSteps(card, inner);
                    card.Controls.Add(Row(
                        Button(T("中止", "Cancel"), false, (s, e) => server.Stop()),
                        Button(T("ログを見る", "Show log"), false, (s, e) => Show(Page.Log))));
                    break;
                default:
                    if (server.State == RunState.Failed)
                    {
                        card.Controls.Add(Status(T("エラーで止まりました", "Stopped with an error"), Bad));
                        // (the card below then offers the recommended model: say which one stopped)
                        if (!string.IsNullOrEmpty(server.ThisRunModel))
                            card.Controls.Add(Label(T($"止まったモデル: {server.ThisRunModel}", $"Model that stopped: {server.ThisRunModel}"), Small, Muted));
                        var cause = CauseText(Lines.FailureCause(server.Log));
                        if (cause != null) card.Controls.Add(Wrap(cause, inner, Body));
                        if (server.LastError.Length > 0) card.Controls.Add(Wrap(server.LastError, inner, cause != null ? Small : Body, Muted));
                        else if (cause == null)
                            card.Controls.Add(Wrap(T("理由はログに出ています。", "The log shows why."), inner, Body, Muted));
                        card.Controls.Add(Row(Button(T("ログを見る", "Show log"), false, (s, e) => Show(Page.Log))));
                    }
                    else
                        card.Controls.Add(Status(T("止まっています", "Stopped"), Idle));
                    if (afterLending != null)
                        card.Controls.Add(Status(T("GPU を貸すのをやめて、起動の準備をしています…", "Stopping the lending to start the model…"), Purple));
                    else if (LendOnly)
                    {
                        card.Controls.Add(Wrap(T("この PC は GPU を貸すだけにしています。ここでモデルを動かすには、「つながる PC」で役割を「自動」か「メイン」にしてください。",
                                                 "This PC only lends its GPUs. To run a model here, choose Auto or Main on the Other PCs page."), inner, Body, Muted));
                        card.Controls.Add(Row(Button(T("つながる PC へ", "Other PCs"), false, (s, e) => Show(Page.Link))));
                    }
                    else if (worker.InUse)
                    {
                        var who = string.Join(", ", worker.Users.Select(worker.NameOf));
                        card.Controls.Add(Wrap(T($"ほかの PC（{who}）がこの PC の GPU を使っています。その PC がモデルを止めると、ここで起動できます。",
                                                 $"Another PC ({who}) is using this PC's GPUs. Once it stops its model, you can start one here."), inner, Body, heldBack ? Bad : Muted));
                        card.Controls.Add(Row(Button(T("つながる PC へ", "Other PCs"), false, (s, e) => Show(Page.Link))));
                    }
                    else if (conducting && state != null)
                    {
                        TeamPlan(card, inner);
                        Choices(card, inner, Settings.HandTeam
                            ? new List<(Action<Control, int>, int)> { (ModeChoice, 2) }  // pictures and video are roles of the cards then
                            : new List<(Action<Control, int>, int)> { (ModeChoice, 2), (ImageChoice, 2), (VideoChoice, 2) });
                    }
                    else if (FortissimoMode && state != null)
                    {
                        card.Controls.Add(Label(T("フォルティッシモモード", "Fortissimo mode"), Small, Muted));
                        card.Controls.Add(Label(T("載るいちばん大きいモデル", "The largest model that fits"), Big));
                        card.Controls.Add(Wrap(T("この PC の GPU と RAM、つないだ PC の GPU と貸された RAM、この PC のドライブを合わせて、載るいちばん大きいモデルを起動時に選びます。カードにも RAM にも載らない分はドライブから読むので、速いドライブ（NVMe SSD）向きです。速さは 1 秒に 1〜6 トークンほどです（試験段階）。",
                                                 "At the start the largest model is chosen that fits this PC's GPUs and RAM, the linked PCs' GPUs and the RAM they lend, and this PC's drive. What fits neither on the cards nor in RAM is read from the drive, so a fast drive (NVMe SSD) is needed. About 1 to 6 tokens a second (experimental)."), inner, Body, Muted));
                        // What a start without a chosen model would run, and what it would download first.
                        var pick = state.FortissimoPick;
                        if (pick != null)
                        {
                            card.Controls.Add(Wrap(T($"いま起動すると: {State.Str(pick, "name")}（見積もり {State.Num(pick, "speed"):0.0} トークン/秒）",
                                                     $"A start now runs: {State.Str(pick, "name")} (about {State.Num(pick, "speed"):0.0} tokens/s)"), inner, Body));
                            card.Controls.Add(Wrap(State.Flag(pick, "downloaded")
                                ? T("この PC にあるモデルです。モデルのダウンロードはありません。ほかの PC が RAM を貸していると、もっと大きいモデルになることがあります。",
                                    "This model is on this PC: no model is downloaded. With RAM lent by other PCs, a larger model may be chosen.")
                                : T($"この PC に動かせるモデルがないので、最初に {Gib(State.Num(pick, "file_gib"))} をダウンロードします。",
                                    $"No model on this PC runs in this mode, so {Gib(State.Num(pick, "file_gib"))} is downloaded first."), inner, Small, Muted));
                        }
                        card.Controls.Add(Row(
                            Button(T("起動", "Start"), true, (s, e) => StartServer(null)),
                            Button(T("モデルを選んで起動", "Choose the model"), false, (s, e) => Show(Page.Models))));
                        // (one under the other: half the card is too narrow for the three mode buttons)
                        ContextChoice(card, inner);
                        ModeChoice(card, inner);
                        // The model is chosen at the start: the recommended model's split below would be another model's.
                        model = null;
                    }
                    else if (model != null)
                    {
                        var chosen = HomeChosen;
                        card.Controls.Add(Label(chosen ? T("前回選んだモデル", "The model you chose last") : T("おすすめのモデル", "Recommended model"), Small, Muted));
                        card.Controls.Add(Label(State.Str(model, "name"), Big));
                        card.Controls.Add(Speed(State.Num(model, "speed"), Stages(model).Count(s => s.TryGetValue("first", out var f) && f != null), estimate: true));
                        if (!State.Flag(model, "downloaded"))
                            card.Controls.Add(Label(T($"初回は {Gib(State.Num(model, "file_gib"))} をダウンロードします", $"Downloads {Gib(State.Num(model, "file_gib"))} the first time"), Small, Muted));
                        card.Controls.Add(Row(
                            Button(T("起動", "Start"), true, (s, e) => StartHome()),
                            Button(T("ほかのモデルを選ぶ", "Choose another model"), false, (s, e) => Show(Page.Models))));
                        // A model started from the Models page stays here; one click goes back to the recommended one.
                        var best = chosen && state?.Best != null ? state.Model(state.Best) : null;
                        if (best != null) card.Controls.Add(BackToRecommended(State.Str(best, "name")));
                        var lost = LostChoiceText();
                        if (lost != null) card.Controls.Add(Wrap(lost, inner, Small, Bad));
                        if (worker.Running)
                            card.Controls.Add(Wrap(T("使っていない間は、この PC の GPU をほかの PC に貸しています。起動を押すと、貸すのをやめてここで動かします。",
                                                     "While no model runs here, this PC lends its GPUs to other PCs. Start stops the lending and runs the model here."), inner, Small, Muted));
                        // (with the room each needs: the context length has four buttons, the others two)
                        var choices = new List<(Action<Control, int>, int)> { (BoostChoice, 2) };
                        if (!ConductorMode) choices.Add((ContextChoice, 3));
                        if (!ConductorMode && State.Flag(model, "own_engine")) choices.Add((EngineChoice, 2));
                        if (!ConductorMode && State.Flag(model, "vision")) choices.Add((SeeChoice, 2));
                        if (Settings.ConcertoOffered || Settings.FortissimoOffered) choices.Add((ModeChoice, Settings.ConcertoOffered && Settings.FortissimoOffered ? 3 : 2));
                        Choices(card, inner, choices);
                    }
                    else if (state != null)
                        card.Controls.Add(Label(T("この PC で動かせるモデルが見つかりませんでした。", "No model in the catalog fits on this PC."), Body, Muted));
                    break;
            }

            // (Fortissimo: while it starts, the model is not known yet, and `state` holds the ensemble's plan)
            if (FortissimoMode && server.State != RunState.Ready) model = null;
            // How the model is split over the GPUs, in their colors.
            var stages = Stages(model).ToList();
            var map = new GpuMap(state, stages);
            var parts = Enumerable.Range(0, stages.Count).Where(k => HasLayers(stages[k])).OrderBy(k => State.Num(stages[k], "first")).ToList();
            if (parts.Count > 0 && !Held)
            {
                var split = Label(T("GPU ごとの分担（帯の幅は使うメモリの量）", "Each GPU's share (widths: memory it uses)"), Small, Muted);
                split.Margin = new Padding(0, Px(16), 0, 0);
                card.Controls.Add(split);
                // As wide as the memory each GPU uses for the model (in 0.1 GB), not its number of layers: a GPU whose
                // layers run their experts on the CPU holds many layers in little memory.
                var bar = parts.Select(k => ((int)Math.Round(State.Num(stages[k], "used_gib") * 10), map.Color(map.Stage[k]))).ToArray();
                card.Controls.Add(new SplitBar(bar, inner));
                var legend = Row();
                legend.Margin = new Padding(0);
                if (map.Many)
                    foreach (var run in PcRuns(map, stages, parts))
                    {
                        var item = Row(new Dot(map.PcColor(run.pc)) { Margin = new Padding(0, Px(5), Px(6), 0) },
                            Label($"{PcName(run.pc)}  {run.gib:0} GB ・ {T("層", "layers")} {run.first:0}-{run.last:0}", Small, Muted));
                        item.WrapContents = false;
                        item.Margin = new Padding(0, 0, Px(18), 0);
                        legend.Controls.Add(item);
                    }
                else foreach (var k in parts)
                {
                    var s = stages[k];
                    var item = Row(new Dot(map.Color(map.Stage[k])) { Margin = new Padding(0, Px(5), Px(6), 0) },
                        Label($"{ShortGpu(State.Str(s, "gpu"), GpuNames())}  {State.Num(s, "used_gib"):0.#} GB ・ {T("層", "layers")} {State.Num(s, "first"):0}-{State.Num(s, "last"):0}", Small, Muted));
                    item.WrapContents = false;
                    item.Margin = new Padding(0, 0, Px(18), 0);
                    legend.Controls.Add(item);
                }
                var cpu = model != null ? State.Num(model, "cpu_layers") : 0;
                if (cpu > 0) legend.Controls.Add(Label(T($"CPU  {cpu:0} 層", $"CPU  {cpu:0} layers"), Small, Muted));
                card.Controls.Add(legend);
            }
            col.Controls.Add(card);
            Reading(col);

            if (state == null) return;
            var useOf = new Dictionary<int, double>();
            for (int k = 0; k < stages.Count; k++)
                if (map.Stage[k] >= 0) useOf[map.Stage[k]] = (useOf.TryGetValue(map.Stage[k], out var u0) ? u0 : 0) + State.Num(stages[k], "used_gib");
            var gpuList0 = state.Gpus.ToList();
            if (map.Many)
            {
                PcList(col, map, useOf, w, gi => DutyOf(gi, gpuList0[gi], conducting, model, stages, map));
                var ramMany = conducting ? null : RamCard(model, Px(250));
                if (ramMany != null) col.Controls.Add(ramMany);
                foreach (var note in state.Notes)
                    col.Controls.Add(Wrap(NoteText(note), w, Small, Muted));
                col.Controls.Add(Row(LookAgainButton()));
                return;
            }
            Section(col, T("使える GPU", "GPUs"));
            GpuChoice(col, w);
            var gpus = new FlowLayoutPanel { AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, MaximumSize = new Size(w + Px(14), 0), Margin = new Padding(0), BackColor = Color.Transparent };
            var gpuList = state.Gpus.ToList();
            foreach (var gi in map.Order)
                gpus.Controls.Add(GpuCard(gpuList[gi], map.Color(gi), useOf.TryGetValue(gi, out var used) ? used : (double?)null, Px(250), showPc: true,
                                          duty: DutyOf(gi, gpuList[gi], conducting, model, stages, map)));
            var ram = conducting ? null : RamCard(model, Px(250));
            if (ram != null && gpus.Controls.Count > 0) gpus.Controls.Add(ram);
            if (gpus.Controls.Count == 0)
                gpus.Controls.Add(Label(T("GPU が見つかりませんでした。別の PC の GPU を使うか、CPU だけで動かします。",
                    "No GPU was found. Models use the GPUs of other PCs, or run on the CPU alone."), Body, Muted));
            col.Controls.Add(gpus);
            foreach (var note in state.Notes)
                col.Controls.Add(Wrap(NoteText(note), w, Small, Muted));
            col.Controls.Add(Row(LookAgainButton()));
        }

        /// <summary>The engine's notes on the GPUs, in Japanese where the app knows them (the E5, 2026-12-14: 「left out by choice: GPU0 …」 on the Japanese page).</summary>
        static string NoteText(string note)
        {
            const string leftOut = "left out by choice: ";
            if (note.StartsWith(leftOut, StringComparison.Ordinal))
                return T("使わないことにした GPU: ", "Left out by choice: ") + note.Substring(leftOut.Length);
            return Ui.Japanese ? NoteJa(note) ?? note : note;
        }

        // The engine's notes (devices.py, cli.py), which are English, as the Japanese page says them. A browser with a
        // few tabs open is enough for the RAM note, so it was the English line most people saw on Home (2026-12-14).
        static readonly (System.Text.RegularExpressions.Regex Line, string Ja)[] noteJa =
        {
            (new System.Text.RegularExpressions.Regex(@"^other programs hold more RAM than usual \((?<free>[\d.]+) GiB free now\): plans keep (?<keep>[\d.]+) GiB of weights in RAM instead of (?<share>[\d.]+)"),
             "ほかのプログラムがいつもより多く RAM を使っています（いま空き {free} GiB）。RAM に置く重みを {share} GiB から {keep} GiB に減らして見積もっています。プログラムを閉じると、もっと大きなモデルが入ります。"),
            (new System.Text.RegularExpressions.Regex(@"^--skip-gpu (?<name>.+?): no GPU of that name now"),
             "使わないことにした GPU「{name}」がいまは見つかりません。それを除いて続けます。"),
            (new System.Text.RegularExpressions.Regex(@"^(?<dev>\S+) \((?<name>.+)\) is built into the processor and shares the RAM; it is not used"),
             "{name} は CPU に内蔵された GPU で、RAM を共有するため使いません。"),
            (new System.Text.RegularExpressions.Regex(@"^llama\.cpp's Vulkan build did not list the cards \(exit code (?<code>-?\d+)\)"),
             "llama.cpp（Vulkan 版）がカードを一覧にできませんでした（終了コード {code}）。nvidia-smi で調べ直しています。"),
            (new System.Text.RegularExpressions.Regex(@"^(?<names>.+): run through llama\.cpp's Vulkan build, which `up` installs"),
             "{names} は llama.cpp の Vulkan 版で動かします。最初にモデルを起動するときに入れるので、それまでは見積もりに入りません。"),
            (new System.Text.RegularExpressions.Regex(@"^no GPU found on this PC"),
             "この PC に GPU は見つかりませんでした。この PC が受け持つ層は CPU で動かし、残りはほかの PC のカードが受け持ちます。"),
            (new System.Text.RegularExpressions.Regex(@"^drive: the model file's drive reads at (?<rate>[\d.]+) GB/s; experts left in the file would come in at about (?<eff>[\d.]+) GB/s"),
             "モデルのファイルがあるドライブの読み込み: 毎秒 {rate} GB（ファイルに残すエキスパートは毎秒約 {eff} GB で読みます）。"),
            (new System.Text.RegularExpressions.Regex(@"^conductor mode needs at least two cards"),
             "コンチェルトモードには GPU が 2 枚以上（または自分でモデルを動かすほかの PC）が要ります。"),
            (new System.Text.RegularExpressions.Regex(@"^no model in the list can conduct on (?<gpu>.+?) at (?<speed>[\d.]+) tokens/s"),
             "{gpu} で毎秒 {speed} トークン以上で指揮できるモデルが一覧にありません。"),
            (new System.Text.RegularExpressions.Regex(@"^no model fits the other cards fast enough to be an agent"),
             "ほかのカードに、担当として十分な速さで入るモデルがありません。"),
            (new System.Text.RegularExpressions.Regex(@"^(?:note: )?the drive with the model file could not be measured"),
             "モデルのファイルがあるドライブの速さを測れなかったので、エキスパートはすべて GPU か RAM に置く前提で見積もっています。"),
        };

        static string? NoteJa(string note)
        {
            foreach (var (line, ja) in noteJa)
            {
                var m = line.Match(note);
                if (!m.Success) continue;
                var text = ja;
                foreach (var name in line.GetGroupNames())
                    text = text.Replace("{" + name + "}", m.Groups[name].Value);
                return text;
            }
            return null;
        }

        /// <summary>A text that follows the monitor's readings (and turns red when <paramref name="text"/> says so).</summary>
        void LiveText(Control parent, Func<(string text, bool bad)> text, int width, Font font, Color color)
        {
            var first = text();
            var label = Wrap(first.text, width, font, first.bad ? Bad : color);
            parent.Controls.Add(label);
            live.Add(() =>
            {
                if (label.IsDisposed) return;
                var t = text();
                if (label.Text != t.text) label.Text = t.text;
                var c = t.bad ? Bad : color;
                if (label.ForeColor != c) label.ForeColor = c;
            });
        }

        /// <summary>
        /// The running model's speed in large figures: the measured one once the monitor has it, the plan's
        /// estimate before that.
        /// </summary>
        void LiveSpeed(Control parent, Dictionary<string, object> model)
        {
            var estimate = State.Num(model, "speed");
            var gpus = Stages(model).Count(s => s.TryGetValue("first", out var f) && f != null);
            var row = Speed(estimate, gpus, estimate: true);
            var number = (Label)row.Controls[0];
            var unit = (Label)row.Controls[1];
            parent.Controls.Add(row);
            Action update = () =>
            {
                if (row.IsDisposed) return;
                var real = MeasuredSpeed();
                // (Fortissimo: the state's plan of this model is the ensemble's, which may not fit it at all;
                // the estimate of the plan that runs comes from the monitor)
                var planned = estimate > 0 ? estimate : monitor.Last != null && State.Flag(monitor.Last, "running") ? State.Num(monitor.Last, "estimate") : 0;
                var n = real.HasValue ? SpeedText(real.Value) : planned > 0 ? $"{planned:0.0}" : "…";
                var u = SpeedUnit(gpus, real.HasValue ? T("実測", "measured") : T("見込み", "estimate"));
                if (number.Text != n) number.Text = n;
                if (unit.Text != u) unit.Text = u;
            };
            update();
            live.Add(update);
        }

        /// <summary>
        /// What a start is doing and how long it has taken, brought up to date each second: a start of a large model
        /// takes minutes (a viewer: 220 s to load, 163 s to warm up), and Home said only that it can take a few minutes.
        /// </summary>
        void StartingSteps(Control parent, int width)
        {
            Func<string> text = () =>
            {
                var gone = DateTime.Now - server.StartedAt;
                var took = gone.TotalMinutes >= 1
                    ? T($"{(int)gone.TotalMinutes} 分 {gone.Seconds} 秒", $"{(int)gone.TotalMinutes} min {gone.Seconds} s")
                    : T($"{gone.Seconds} 秒", $"{gone.Seconds} s");
                return T($"経過 {took} ・ {PhaseText(server.Phase)}", $"{took} so far · {PhaseText(server.Phase)}");
            };
            var label = Wrap(text(), width, Body);
            parent.Controls.Add(label);
            parent.Controls.Add(Wrap(T("大きいモデルや HDD に置いたモデルは、読み込みに数分かかります。初めての PC では、そのあとのウォームアップも数分かかります。経過はログにも出ます。",
                                       "A large model, or one on a hard disk, takes minutes to load; on a PC's first start the warm-up takes minutes too. The log shows how far it is."),
                                     width, Small, Muted));
            live.Add(() =>
            {
                if (label.IsDisposed) return;
                var t = text();
                if (label.Text != t) label.Text = t;
            });
        }

        /// <summary>The step of a start (<see cref="Lines.Phase"/>) in words.</summary>
        static string PhaseText(string phase)
        {
            switch (phase)
            {
                case "remote": return T("ほかの PC と重みの受け渡しをしています", "Passing weights to and from the other PCs");
                case "load": return T("モデルを GPU と RAM に読み込んでいます", "Loading the model into the GPUs and RAM");
                case "context": return T("会話用のメモリを用意しています", "Preparing memory for the conversation");
                case "warmup": return T("ウォームアップ中です（GPU 用の処理を準備しています）", "Warming up (preparing the GPU code)");
                default: return T("モデルを起動しています", "Starting the model");
            }
        }

        /// <summary>Why a model stopped (<see cref="Lines.FailureCause"/>) and what to do, else null.</summary>
        static string? CauseText(string? cause)
        {
            switch (cause)
            {
                case "vram": return T("GPU のメモリが足りませんでした。コンテキストを短くするか、小さいモデルを選んでください。ほかのアプリが GPU を使っていないかも確かめてください。",
                                      "A GPU ran out of memory. Choose a shorter context or a smaller model, and check that no other app is using the GPU.");
                case "ram": return T("この PC の RAM が足りませんでした。ほかのアプリを閉じるか、小さいモデルを選んでください。",
                                     "This PC ran out of RAM. Close other apps or choose a smaller model.");
                case "port": return T("使うポートがほかのプログラムに使われていました。そのプログラムを閉じてから、もう一度起動してください。",
                                      "Another program is using the port. Close it and start again.");
                case "file": return T("モデルのファイルを読めませんでした。ダウンロードが途中で切れたか、ファイルが壊れているかもしれません。どのファイルかはログに出ています。",
                                      "The model file cannot be read: its download may have been cut off, or the file is damaged. The log names the file.");
                case "remote": return T("ほかの PC の GPU につながりませんでした。その PC で GPUEnsemble が動いているか、「つながる PC」で確かめてください。",
                                        "The other PC's GPUs could not be reached. Check on the Other PCs page that GPUEnsemble runs there.");
                case "disk": return T("保存先のドライブの空きが足りません。「モデル」の画面で、いらないモデルを削除するか、保存先を空きの多いドライブに変えてください。",
                                      "The drive the models are saved on is full. On the Models page, delete models you do not need or choose a folder on a roomier drive.");
                case "network": return T("Hugging Face からダウンロードできませんでした。インターネットにつながっているか確かめて、もう一度始めてください（続きからダウンロードします）。",
                                         "The download from Hugging Face failed. Check the internet connection and start again (it goes on from where it stopped).");
                default: return null;
            }
        }

        /// <summary>The speed the monitor measured on the running model's answers, if it has one.</summary>
        double? MeasuredSpeed()
        {
            var m = monitor.Last;
            if (m == null || !State.Flag(m, "running") || !m.TryGetValue("speed", out var v) || v == null) return null;
            return State.Num(m, "speed");
        }

        /// <summary>The model's state now, its estimate beside a measured speed, and the part that takes the longest, from the monitor.</summary>
        (string, bool) MonitorText()
        {
            var m = monitor.Last;
            if (m == null) return (T("実際の速さを調べています…", "Reading the real speed…"), false);
            if (!State.Flag(m, "running")) return (T("モニタがこのモデルを見つけられません", "The monitor does not see this model"), false);
            string text;
            var now = State.Flag(m, "busy") ? T("回答中", "answering") : T("待機中", "idle");
            if (MeasuredSpeed().HasValue)
                text = State.Num(m, "estimate") > 0
                    ? T($"いま {now} ・ 見込みは {State.Num(m, "estimate"):0.0} トークン/秒", $"Now {now} · the estimate was {State.Num(m, "estimate"):0.0} tokens/s")
                    : T($"いま {now}", $"Now {now}");  // (no estimate: an older engine; it said "estimate 0.0")
            else if (m.ContainsKey("ready") && !State.Flag(m, "ready"))
                text = T("ウォームアップ中です", "Warming up");
            else if (State.Flag(m, "busy"))
                text = T("最初の質問に回答中です。実際の速さは回答のあとに出ます", "Answering its first question; the real speed shows after the answer");
            else
                text = T("実際の速さは最初の回答のあとに出ます", "The real speed shows after the first answer");
            var slowest = State.Str(m, "slowest");
            if (slowest.Length > 0)
            {
                text += T($"\nいちばん時間がかかる部分: {(slowest == "CPU" ? "CPU" : ShortGpu(slowest))}",
                          $"\nSlowest part: {(slowest == "CPU" ? "CPU" : ShortGpu(slowest))}");
                if (State.Flag(m, "slowest_cpu_experts"))
                    text += T("（その層のエキスパートを CPU が計算する時間を含む）", " (with the time the CPU takes for its layers' experts)");
            }
            text += SlowReasonText(m);
            var slow = State.Num(m, "speed") > 0 && State.Num(m, "estimate") > 0 && State.Num(m, "speed") < 0.8 * State.Num(m, "estimate");
            return (text, slow);
        }

        /// <summary>The monitor's guess at why the model runs far below its estimate (a full card, RAM used up), or "".</summary>
        string SlowReasonText(Dictionary<string, object> m)
        {
            if (!m.TryGetValue("slow_reasons", out var v) || !(v is object[] reasons)) return "";
            var text = "";
            foreach (var o in reasons)
            {
                if (!(o is Dictionary<string, object> r)) continue;
                var kind = State.Str(r, "kind");
                if (kind == "vram_full")
                    text += T($"\n見込みよりかなり遅い原因の候補: {ShortGpu(State.Str(r, "gpu"))} のメモリが満杯です（{State.Num(r, "used_gib"):0.0} / {State.Num(r, "total_gib"):0.0} GiB）。"
                              + "Windows はあふれた分を PC の RAM に移すため、数倍遅くなります。このカードを使うほかのソフトを閉じるか、文脈を短くしてください",
                              $"\nLikely why it is far below the estimate: {ShortGpu(State.Str(r, "gpu"))} is full ({State.Num(r, "used_gib"):0.0} / {State.Num(r, "total_gib"):0.0} GiB). "
                              + "Windows moves what does not fit into the PC's RAM, which is several times slower. Close other programs that use this card, or choose a shorter context");
                else if (kind == "ram_short")
                    text += T($"\n見込みよりかなり遅い原因の候補: PC の RAM の空きが {State.Num(r, "free_gib"):0.0} GiB しかなく、RAM に置いた重みをディスクから読み直しています。ほかのソフトを閉じるか、小さいモデルを選んでください",
                              $"\nLikely why it is far below the estimate: only {State.Num(r, "free_gib"):0.0} GiB of RAM is free, so the weights kept in RAM are read back from the drive. Close other programs, or choose a smaller model");
            }
            return text;
        }

        /// <summary>A measured speed: slow models (a few tokens/s) need the second decimal to tell runs apart.</summary>
        static string SpeedText(double speed) => speed.ToString(speed < 10 ? "0.00" : "0.0");

        /// <summary>A card's memory, heat, clock and load now, from the monitor; red when the driver slowed it down.</summary>
        (string, bool) GpuNow(int index, string? endpoint, string? pc)
        {
            var g = monitor.Gpu(index, endpoint, pc);
            if (g == null)
            {
                // A card of another PC whose worker does not tell its readings (GPUEnsemble 0.1.0 there), or that holds
                // no part of the running model: the monitor does not ask about it.
                if (endpoint != null && monitor.Last != null && State.Flag(monitor.Last, "running"))
                    return (T("いまの状態はわかりません\n（相手の PC の GPUEnsemble が古いなど）",
                              "Its readings are not known\n(GPUEnsemble there may be older)"), false);
                return (T("いまの状態を調べています…", "Reading it…"), false);
            }
            // Two lines of a fixed shape, so that the cards keep the same height whatever the numbers.
            var text = T($"いま {State.Num(g, "used_gib"):0.0} / {State.Num(g, "total_gib"):0.0} GB ・ {State.Num(g, "temp_c"):0} ℃\n{State.Num(g, "clock_mhz"):0} MHz ・ 負荷 {State.Num(g, "load"):0}%",
                         $"Now {State.Num(g, "used_gib"):0.0} / {State.Num(g, "total_gib"):0.0} GB · {State.Num(g, "temp_c"):0} °C\n{State.Num(g, "clock_mhz"):0} MHz · load {State.Num(g, "load"):0}%");
            var down = State.Flag(g, "clock_down");
            if (down) text += T("\nクロック低下（省電力）", "\nClocks lowered (power saving)");
            if (State.Flag(g, "hot")) text += T("\n温度が高めです", "\nRunning hot");
            return (text, down || State.Flag(g, "hot"));
        }

        /// <summary>nvidia-smi's number of a card on its own PC, from the name the engine gives it ("GPU1 NVIDIA ..."), else -1.</summary>
        static int GpuIndex(Dictionary<string, object> g)
        {
            var name = State.Str(g, "name");
            if (!name.StartsWith("GPU", StringComparison.Ordinal)) return -1;
            var end = name.IndexOf(' ');
            return end > 3 && int.TryParse(name.Substring(3, end - 3), out var i) ? i : -1;
        }

        // --- which card runs what ----------------------------------------------------------------------

        /// <summary>
        /// What a card does, under its name: the model it holds (ensemble: the model and its layers; concerto: the member's
        /// role and model, and how many cards the member spans), or "not used". Running in concerto mode it follows the
        /// monitor (each card's <c>member</c>), so it shows the team that really runs; before the monitor reads a card,
        /// and when stopped, the plan in <c>state</c>. <c>none</c>: the card holds nothing (the line is dimmed).
        /// </summary>
        Func<(string text, bool none)>? DutyOf(int gi, Dictionary<string, object> g, bool conducting,
                                               Dictionary<string, object>? model, List<Dictionary<string, object>> stages, GpuMap map)
        {
            if (state == null) return null;
            var running = server.State == RunState.Ready;
            var head = running ? T("担当: ", "Runs: ") : T("担当（予定）: ", "Will run: ");
            if (!conducting)
            {
                if (model == null) return null;
                var mine = Enumerable.Range(0, stages.Count).Where(k => map.Stage[k] == gi).Select(k => stages[k]).ToList();
                // (Fortissimo places the model with its own plan, which `state` does not hold: say nothing rather than "not used")
                if (mine.Count == 0 && FortissimoMode) return null;
                if (mine.Count == 0) return () => (T("担当なし", "Not used"), true);
                var layered = mine.Where(HasLayers).ToList();
                var part = layered.Count > 0
                    ? T($"層 {layered.Min(x => State.Num(x, "first")):0}-{layered.Max(x => State.Num(x, "last")):0}", $"layers {layered.Min(x => State.Num(x, "first")):0}-{layered.Max(x => State.Num(x, "last")):0}")
                    : T("出力の層", "output layer");
                var text = head + State.Str(model, "name") + T($"\n{part}", $"\n{part}");
                return () => (text, false);
            }
            var plan = PlanDuty(g, head);
            if (!running) return () => plan;
            var index = GpuIndex(g);
            var here = State.Flag(g, "here");
            var endpoint = here ? null : State.Str(g, "endpoint");
            var pc = here ? null : State.Str(g, "pc");
            return () =>
            {
                var m = monitor.Last;
                var read = m != null && State.Flag(m, "running") && index >= 0 ? monitor.Gpu(index, endpoint, pc) : null;
                // (another PC's member is read on its first card only: the others keep the plan)
                if (read == null) return plan;
                var name = State.Str(read, "member");
                if (name.Length == 0) return plan.none ? plan : (T("担当なし", "Not used"), true);
                var o = Members(m!).FirstOrDefault(x => State.Str(x, "name") == name);
                if (o == null) return plan;
                var cards = MemberCards(m!, name).ToList();
                var vram = cards.Count > 0 ? cards.Sum(x => State.Num(x, "total_gib")) : State.Num(g, "vram_gib");
                return (head + RoleName(o) + "\n" + State.Str(o, "model") + Spans(Math.Max(1, cards.Count))
                        + RamPart(State.Str(o, "model"), 0, vram), false);
            };
        }

        /// <summary>The planned team's member on a card (<c>state</c>'s <c>team</c>: <c>gpus</c> are card names, <c>pc</c> its PC).</summary>
        (string text, bool none) PlanDuty(Dictionary<string, object> g, string head)
        {
            var name = State.Str(g, "name");
            var here = State.Flag(g, "here");
            foreach (var m in state!.TeamMembers)
            {
                var gpus = (m.TryGetValue("gpus", out var v) && v is object[] a ? a : new object[0]).Select(x => Convert.ToString(x) ?? "").ToList();
                if (!gpus.Contains(name) || State.Flag(m, "here") != here || (!here && State.Str(m, "pc") != State.Str(g, "pc"))) continue;
                var vram = state.Gpus.Where(x => gpus.Contains(State.Str(x, "name")) && State.Flag(x, "here") == here
                                                 && (here || State.Str(x, "pc") == State.Str(g, "pc"))).Sum(x => State.Num(x, "vram_gib"));
                return (head + RoleName(m) + "\n" + State.Str(m, "model_name") + Spans(gpus.Count)
                        + RamPart(State.Str(m, "model"), State.Num(m, "file_gib"), vram), false);
            }
            return (T("担当なし", "Not used"), true);
        }

        /// <summary>"(2 枚で分担)" for a member over several cards.</summary>
        static string Spans(int cards) => cards > 1 ? T($"（{cards} 枚で分担）", $" (over {cards} cards)") : "";

        /// <summary>
        /// A member's model that does not fit in its cards' memory keeps the rest in RAM, and the CPU computes that part
        /// (an MoE model's experts, as the code agent on a 4 GB laptop card): about the file less the cards' memory.
        /// </summary>
        string RamPart(string modelId, double fileGib, double vramGib)
        {
            var entry = state?.Model(modelId);
            var file = entry != null && State.Num(entry, "file_gib") > 0 ? State.Num(entry, "file_gib") : fileGib;
            var ram = file - vramGib;
            return ram >= 1 ? T($"\n約 {ram:0} GB は RAM（CPU が計算）", $"\n~{ram:0} GB in RAM (computed by the CPU)") : "";
        }

        static IEnumerable<Dictionary<string, object>> Members(Dictionary<string, object> snap) =>
            snap.TryGetValue("members", out var v) && v is object[] a ? a.OfType<Dictionary<string, object>>() : Enumerable.Empty<Dictionary<string, object>>();

        /// <summary>The monitor's cards that hold a concerto member (<c>member</c>).</summary>
        static IEnumerable<Dictionary<string, object>> MemberCards(Dictionary<string, object> snap, string member) =>
            snap.TryGetValue("gpus", out var v) && v is object[] a
                ? a.OfType<Dictionary<string, object>>().Where(x => State.Str(x, "member") == member)
                : Enumerable.Empty<Dictionary<string, object>>();

        /// <summary>Where a running member is, for the team lines on Home: "RTX 4090 ・ DESKTOP-4090".</summary>
        string MemberWhere(Dictionary<string, object> snap, Dictionary<string, object> o)
        {
            var cards = MemberCards(snap, State.Str(o, "name")).ToList();
            var names = cards.Count > 0 ? cards.Select(x => ShortGpu(State.Str(x, "name"))).ToList() : new List<string> { ShortGpu(State.Str(o, "gpu")) };
            if (names.All(n => n.Length == 0)) return "";
            var where = string.Join(" + ", names.GroupBy(n => n).Select(x => x.Count() > 1 ? $"{x.Key} ×{x.Count()}" : x.Key));
            if (!State.Flag(o, "here"))
            {
                var pc = cards.Select(x => State.Str(x, "pc")).FirstOrDefault(x => x.Length > 0)
                         ?? state?.TeamMembers.Where(x => State.Str(x, "name") == State.Str(o, "name")).Select(x => State.Str(x, "pc")).FirstOrDefault() ?? "";
                if (pc.Length > 0) where += " ・ " + PcName(pc);
            }
            return where;
        }

        /// <summary>The line under a card's name that says what it runs (updated with the monitor).</summary>
        void LiveDuty(Control parent, Func<(string text, bool none)> duty, int width)
        {
            var first = duty();
            var label = Wrap(first.text, width, Small, first.none ? Muted : Gold);
            label.Margin = new Padding(0, Px(2), 0, Px(4));
            parent.Controls.Add(label);
            live.Add(() =>
            {
                if (label.IsDisposed) return;
                var t = duty();
                if (label.Text != t.text) label.Text = t.text;
                var c = t.none ? Muted : Gold;
                if (label.ForeColor != c) label.ForeColor = c;
            });
        }

        /// <summary>
        /// Ensemble: the part of the model that stays in this PC's RAM, as a card after the GPUs, when the plan has one:
        /// layers the CPU runs (<c>cpu_layers</c>), or an MoE model's experts left in RAM (<c>layout.experts_on_gpu</c> below 1).
        /// </summary>
        Card? RamCard(Dictionary<string, object>? model, int cardW)
        {
            if (model == null || Held) return null;
            var layout = model.TryGetValue("layout", out var v) ? v as Dictionary<string, object> : null;
            if (layout != null && State.Flag(layout, "there")) return null;  // the whole model runs on the other PC
            var cpu = State.Num(model, "cpu_layers");
            var experts = layout != null && layout.TryGetValue("experts_on_gpu", out var e) && e != null ? State.Num(layout, "experts_on_gpu") : 1.0;
            if (cpu <= 0 && experts >= 0.995) return null;
            var c = Card(band: Ui.Idle);
            c.MinimumSize = new Size(cardW, 0);
            c.MaximumSize = new Size(cardW, 0);
            c.Controls.Add(Label(T("この PC", "This PC"), Small, Muted));
            c.Controls.Add(Label(T("RAM（CPU）", "RAM (CPU)"), H2));
            var head = server.State == RunState.Ready ? T("担当: ", "Runs: ") : T("担当（予定）: ", "Will run: ");
            var lines = new List<string> { head + State.Str(model, "name") };
            if (cpu > 0) lines.Add(T($"層 {cpu:0} 個を CPU が計算", $"{cpu:0} layers on the CPU"));
            if (experts < 0.995)
            {
                var gib = State.Num(model, "file_gib") * (1 - experts);
                lines.Add(T($"エキスパートの {(1 - experts) * 100:0}%（約 {gib:0} GB）を RAM に置き CPU が計算",
                            $"{(1 - experts) * 100:0}% of the experts (~{gib:0} GB) in RAM, computed by the CPU"));
            }
            var w = cardW - Px(46);
            var label = Wrap(string.Join("\n", lines), w, Small, Gold);
            label.Margin = new Padding(0, Px(2), 0, Px(4));
            c.Controls.Add(label);
            return c;
        }

        /// <summary>One GPU as a card: where it is, its name, and what the model will use of its memory.</summary>
        Card GpuCard(Dictionary<string, object> g, Color color, double? used, int cardW, bool showPc, Func<(string text, bool none)>? duty = null)
        {
            var c = Card(band: color);
            c.MinimumSize = new Size(cardW, 0);
            c.MaximumSize = new Size(cardW, 0);
            if (showPc)
                c.Controls.Add(Label(State.Flag(g, "here") ? T("この PC", "This PC") : T($"別の PC（{State.Str(g, "pc")}）", $"Other PC ({State.Str(g, "pc")})"), Small, Muted));
            var on = GpuUsed(g);
            c.Controls.Add(Label(ShortGpu(State.Str(g, "name"), GpuNames()), H2, on ? Ink : Muted));
            var editing = EditingTeam && on;
            if (duty != null && !Held && !editing) LiveDuty(c, duty, cardW - Px(46));
            var vram = State.Num(g, "vram_gib");
            if (used.HasValue && !Held)
            {
                c.Controls.Add(new Meter(vram > 0 ? used.Value / vram : 0, color, color, cardW - Px(46), 6));
                c.Controls.Add(Label(showPc ? T($"{used.Value:0.#} / {Gib(vram)} 使用（予定）", $"{used.Value:0.#} / {Gib(vram)} planned")
                    : $"{used.Value:0.#} / {Gib(vram)}", Small, Muted));
            }
            else
                c.Controls.Add(Label(T($"メモリ {Gib(vram)}", $"{Gib(vram)} of memory"), Small, Muted));
            var index = GpuIndex(g);
            var here = State.Flag(g, "here");
            var endpoint = here ? null : State.Str(g, "endpoint");
            var pc = here ? null : State.Str(g, "pc");
            if (server.State == RunState.Ready && index >= 0 && (here || !string.IsNullOrEmpty(endpoint)))
                LiveText(c, () => GpuNow(index, endpoint, pc), cardW - Px(46), Small, Ink);
            if (Settings.ManualGpus && !Held)
            {
                var name = State.Str(g, "name");
                c.Controls.Add(Check(T("使う", "Use"), on, use => SetGpuUsed(name, use)));
            }
            if (editing) TeamPickers(c, g, cardW - Px(46));
            return c;
        }

        /// <summary>The names of the cards in <c>state</c>, to number two cards of one model (<see cref="ShortGpu(string, IEnumerable{string})"/>).</summary>
        List<string> GpuNames() => state == null ? new List<string>() : state.Gpus.Select(x => State.Str(x, "name")).ToList();

        /// <summary>A card the user did not leave out (<c>state</c>'s <c>used</c>; an older engine says nothing: used).</summary>
        static bool GpuUsed(Dictionary<string, object> g) => !g.TryGetValue("used", out var v) || !(v is bool b) || b;

        /// <summary>
        /// The manual choice of GPUs over the cards on Home: off (the default), every card found runs models; ticked,
        /// each card gets its own box, and the cards left unticked are left out of the plan (<c>--skip-gpu</c>).
        /// </summary>
        void GpuChoice(Control col, int w)
        {
            if (Held || state == null || !state.Gpus.Any()) return;
            var manual = Settings.ManualGpus;
            col.Controls.Add(Check(T("使う GPU を手動で選ぶ", "Choose the GPUs myself"), manual, SetManualGpus));
            var off = state.Gpus.Count(g => !GpuUsed(g));
            string text;
            if (!manual)
                text = T("オフのときは、見つかった GPU（つないだ PC の GPU も）をすべて自動で使います。",
                         "When off, every GPU found is used, those of linked PCs too.");
            else
                text = T("チェックを外した GPU はモデルに使いません。", "The GPUs left unticked do not run models.")
                       + (off > 0 ? T($"（いま {off} 枚を外しています）", $" ({off} left out now)") : "")
                       + T(" 別の PC の GPU を外すと、その PC にモデルをまるごと任せる動かし方は使いません。",
                           " With a GPU of another PC left out, that PC is not asked to run a whole model itself.");
            if (server.Running || server.State == RunState.Ready)
                text += T(" 変更は次に起動したときから効きます。", " Changes apply from the next start.");
            col.Controls.Add(Wrap(text, w, Small, Muted));
            TeamCheck(col, w);
        }

        void SetManualGpus(bool on)
        {
            try { Settings.ManualGpus = on; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            ReadState();  // the models and their plans change with the cards
        }

        void SetGpuUsed(string name, bool use)
        {
            try
            {
                var skipped = Settings.SkippedGpus;
                skipped.RemoveAll(n => n == name);
                if (!use) skipped.Add(name);
                Settings.SkippedGpus = skipped;
            }
            catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            ReadState();
        }

        /// <summary>The PCs that hold a stretch of layers, in order, with the first and last layer of each stretch.</summary>
        static List<(string pc, double first, double last, double gib)> PcRuns(GpuMap map, List<Dictionary<string, object>> stages, List<int> parts)
        {
            var runs = new List<(string pc, double first, double last, double gib)>();
            foreach (var k in parts)
            {
                var pc = map.Pc(map.Stage[k]);
                var first = State.Num(stages[k], "first");
                var last = State.Num(stages[k], "last");
                var gib = State.Num(stages[k], "used_gib");
                if (runs.Count > 0 && runs[runs.Count - 1].pc == pc)
                {
                    var r = runs[runs.Count - 1];
                    runs[runs.Count - 1] = (pc, r.first, last, r.gib + gib);
                }
                else
                    runs.Add((pc, first, last, gib));
            }
            return runs;
        }

        /// <summary>PCs whose rows on the home page are open to show their GPUs.</summary>
        readonly HashSet<string> openPcs = new HashSet<string>();

        /// <summary>Opens a PC's row on the home page (<c>--open-pc NAME</c>, for <c>--capture</c>).</summary>
        public void OpenPc(string pc) => openPcs.Add(pc);

        /// <summary>
        /// For pictures of a running model without running one (with <c>--state</c>): Home as if the model of the monitor
        /// reading in <paramref name="file"/> (<c>monitor --json</c>'s line) ran, ensemble or concerto mode by its <c>mode</c>.
        /// </summary>
        public void PretendRunning(string file)
        {
            if (!(new System.Web.Script.Serialization.JavaScriptSerializer().DeserializeObject(
                    System.IO.File.ReadAllText(file, System.Text.Encoding.UTF8)) is Dictionary<string, object> d)) return;
            monitor.Pretend(d);
            var conductor = State.Str(d, "mode") == "conductor";
            server.Pretend(conductor, conductor ? null : State.Str(d, "model"));
        }

        /// <summary>
        /// Many GPUs: one row per PC (its color, where it is, its GPUs, their memory side by side), in the order
        /// of the model's split; a row opens to show that PC's GPUs as cards.
        /// </summary>
        void PcList(Control col, GpuMap map, Dictionary<int, double> useOf, int w, Func<int, Func<(string text, bool none)>?> duty)
        {
            var gpuList = state!.Gpus.ToList();
            var head = Row(Label(T("使える GPU", "GPUs"), H2),
                Label(T($"PC {map.Pcs.Count} 台 ・ GPU {gpuList.Count} 枚", $"{map.Pcs.Count} PCs · {gpuList.Count} GPUs"), Body, Muted));
            head.WrapContents = false;
            head.Margin = new Padding(0, Px(14), 0, Px(10));
            head.Controls[1].Margin = new Padding(Px(12), Px(5), 0, 0);
            col.Controls.Add(head);
            GpuChoice(col, w);

            var list = Card();
            list.Padding = new Padding(0, Px(6), 0, Px(6));
            list.MinimumSize = new Size(w, 0);
            list.MaximumSize = new Size(w, 0);
            int nameW = Px(220), gpuW = Px(200), meterW = Math.Max(Px(120), w - nameW - gpuW - Px(130));
            foreach (var (pc, cards) in map.Pcs)
            {
                var color = map.PcColor(pc);
                var open = openPcs.Contains(pc) || EditingTeam;  // the cards' roles are chosen in the rows
                var here = cards.Any(i => State.Flag(gpuList[i], "here"));
                var row = new PcRow(color, open) { Width = w - Px(2), Height = Px(62) };
                row.Click += (s, e) => { if (!openPcs.Remove(pc)) openPcs.Add(pc); Render(); };

                var name = Label(PcName(pc), Bold);
                name.Location = new Point(Px(22), Px(12));
                name.MaximumSize = new Size(nameW - Px(10), Px(22));
                var count = T($"GPU {cards.Count} 枚", $"{cards.Count} GPU{(cards.Count > 1 ? "s" : "")}");
                var where = Label(here ? count : T("別の PC ・ ", "Other PC · ") + count, Small, Muted);
                where.Location = new Point(Px(22), Px(34));
                var kinds = cards.GroupBy(i => ShortGpu(State.Str(gpuList[i], "name")))
                    .Select(gr => gr.Count() > 1 ? $"{gr.Key} ×{gr.Count()}" : gr.Key);
                var gpusText = Label(string.Join(" ・ ", kinds), Small, Ink);
                gpusText.MaximumSize = new Size(gpuW - Px(10), Px(40));
                gpusText.Location = new Point(nameW, Px(22));
                var mem = cards.Select(i => (State.Num(gpuList[i], "vram_gib"), useOf.TryGetValue(i, out var u) ? u : 0.0)).ToArray();
                var meter = new MultiMeter(mem, color, meterW) { Location = new Point(nameW + gpuW, Px(16)) };
                var used = mem.Sum(m => m.Item2);
                var total = mem.Sum(m => m.Item1);
                var memText = Label(used > 0 ? T($"{used:0} / {Gib(total)} 使用（予定）", $"{used:0} / {Gib(total)} planned") : T($"メモリ {Gib(total)}", $"{Gib(total)} of memory"), Small, Muted);
                memText.Location = new Point(nameW + gpuW, Px(32));
                var arrow = Label(open ? "▾" : "▸", Body, Muted);
                arrow.Location = new Point(w - Px(40), Px(20));
                foreach (var c in new Control[] { name, where, gpusText, meter, memText, arrow })
                {
                    c.Click += (s, e) => row.PerformClick();
                    c.Cursor = Cursors.Hand;
                    row.Controls.Add(c);
                }
                list.Controls.Add(row);

                if (open)
                {
                    var detail = new FlowLayoutPanel
                    {
                        AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, BackColor = Color.Transparent,
                        MaximumSize = new Size(w - Px(20), 0), Margin = new Padding(Px(20), Px(6), 0, Px(6)),
                    };
                    var cardW = Math.Max(Px(180), (w - Px(40)) / 4 - Px(14));
                    foreach (var i in cards)
                        detail.Controls.Add(GpuCard(gpuList[i], color, useOf.TryGetValue(i, out var u) ? u : (double?)null, cardW, showPc: false, duty: duty(i)));
                    list.Controls.Add(detail);
                }
            }
            col.Controls.Add(list);
        }

        /// <summary>"13.0 tokens/s · 3 GPUs": the speed in large figures.</summary>
        static FlowLayoutPanel Speed(double speed, int gpus, bool estimate = false)
        {
            var row = Row(
                new Label { Text = $"{speed:0.0}", Font = Huge, ForeColor = Ink, AutoSize = true, Margin = new Padding(0, 0, Px(6), 0), UseMnemonic = false },
                new Label
                {
                    Text = SpeedUnit(gpus, estimate ? T("見込み", "estimate") : null),
                    Font = Body, ForeColor = Muted, AutoSize = true, Margin = new Padding(0, Px(22), 0, 0), UseMnemonic = false,
                });
            row.WrapContents = false;
            row.Margin = new Padding(0, 0, 0, Px(4));
            return row;
        }

        /// <summary>"tokens/s (estimate) · on 3 GPUs": what stands beside the large figures.</summary>
        static string SpeedUnit(int gpus, string? kind) =>
            (kind != null ? T($"トークン/秒（{kind}）", $"tokens/s ({kind})") : T("トークン/秒", "tokens/s")) +
            (gpus > 0 ? T($" ・ GPU {gpus} 枚で動作", $" · on {gpus} GPU{(gpus > 1 ? "s" : "")}") : "");

        /// <summary>Where models are downloaded, with the free space there, and a button to choose another folder.</summary>
        void ModelsFolder(Control col, int w)
        {
            var card = Card();
            card.MinimumSize = new Size(w, 0);
            card.MaximumSize = new Size(w, 0);
            card.Margin = new Padding(0, Px(10), 0, 0);
            var folder = state!.ModelsDir;
            var chosen = Settings.ModelsDir != null;
            card.Controls.Add(Label(T("モデルの保存先", "Where models are saved"), Bold));
            card.Controls.Add(Wrap(folder, w - Px(48), Body, Ink));
            var free = FreeSpace(folder);
            card.Controls.Add(Label((free != null ? T($"空き {Gib(free.Value)}", $"{Gib(free.Value)} free") : T("フォルダがまだありません（最初のダウンロードで作ります）", "The folder does not exist yet (the first download makes it)"))
                + (chosen ? "" : T("　・ 既定の場所（このアプリのフォルダの data\\models）", " · the default (data\\models in this app's folder)")), Small, Muted));
            var busy = server.Running || worker.InUse || afterLending != null || (pull != null && pull.Running);
            var change = Button(T("変更…", "Change…"), false, (s, e) => ChooseModelsFolder());
            change.Enabled = !busy;
            var row = Row(change);
            if (chosen)
            {
                var reset = Button(T("既定に戻す", "Use the default"), false, (s, e) => { Settings.ModelsDir = null; RestartLending(); ReadState(); });
                reset.Enabled = !busy;
                row.Controls.Add(reset);
            }
            card.Controls.Add(row);
            card.Controls.Add(Wrap(busy ? T("モデルの起動中やダウンロード中は変えられません。", "It cannot change while a model runs or downloads.")
                : T("変えても、ダウンロード済みのモデルは移動しません（前の保存先に残ります）。", "Models already downloaded are not moved; they stay in the old folder."), w - Px(48), Small, Muted));
            if (OnNetwork(folder))
                card.Controls.Add(Wrap(T("共有フォルダです。ほかの PC でも同じフォルダを選ぶと、モデルのダウンロードは 1 回で済みます（同じモデルを同時に落とすときは、片方が終わるのを待ちます）。読み込みはネットワークの速さになるので、この PC の SSD より遅くなります。",
                                         "This is a shared folder. Choose the same folder on the other PCs and each model is downloaded once (a PC waits while another downloads the same model). Models load at the network's speed, slower than from this PC's SSD."),
                                       w - Px(48), Small, Muted));
            col.Controls.Add(card);
        }

        /// <summary>Whether a folder is on another computer: a \\server\share path or a mapped network drive.</summary>
        static bool OnNetwork(string folder)
        {
            try
            {
                if (string.IsNullOrEmpty(folder)) return false;
                if (folder.StartsWith(@"\\")) return !folder.StartsWith(@"\\?\") || folder.StartsWith(@"\\?\UNC\", StringComparison.OrdinalIgnoreCase);
                var root = System.IO.Path.GetPathRoot(System.IO.Path.GetFullPath(folder));
                return new System.IO.DriveInfo(root).DriveType == System.IO.DriveType.Network;
            }
            catch (Exception) { return false; }
        }

        [System.Runtime.InteropServices.DllImport("kernel32.dll", CharSet = System.Runtime.InteropServices.CharSet.Unicode, SetLastError = true)]
        [return: System.Runtime.InteropServices.MarshalAs(System.Runtime.InteropServices.UnmanagedType.Bool)]
        static extern bool GetDiskFreeSpaceEx(string directory, out ulong freeToCaller, out ulong total, out ulong totalFree);

        static double? FreeSpace(string folder)
        {
            try
            {
                if (!System.IO.Directory.Exists(folder)) return null;
                // GetDiskFreeSpaceEx takes a shared folder (\\server\share) too, which DriveInfo does not.
                if (!GetDiskFreeSpaceEx(System.IO.Path.GetFullPath(folder), out var free, out _, out _)) return null;
                return free / (1024.0 * 1024 * 1024);
            }
            catch (Exception) { return null; }
        }

        void ChooseModelsFolder()
        {
            using (var dialog = new FolderBrowserDialog
            {
                Description = T("モデルを保存するフォルダを選んでください。大きいモデルは 60 GB ほどあります。英数字だけのパスがおすすめです。",
                                "Choose the folder to save models in. Large models take about 60 GB. A path of plain letters and digits is best."),
                ShowNewFolderButton = true,
                SelectedPath = state?.ModelsDir ?? "",
            })
            {
                if (dialog.ShowDialog(this) != DialogResult.OK || string.IsNullOrEmpty(dialog.SelectedPath)) return;
                var path = dialog.SelectedPath;
                if (path.Any(c => c > 127) || path.Contains(' '))
                {
                    var go = MessageBox.Show(this, T("このパスには日本語や空白が入っています。llama.cpp が読めないことがあるため、英数字だけのフォルダをおすすめします。このまま使いますか？",
                                                    "This path has non-ASCII characters or spaces, which llama.cpp may fail to read. A plain path is recommended. Use it anyway?"),
                        "GPUEnsemble", MessageBoxButtons.YesNo, MessageBoxIcon.Warning);
                    if (go != DialogResult.Yes) return;
                }
                Settings.ModelsDir = path;
                AppendLog("[app] models folder: " + path);
                RestartLending();  // a model this PC runs for another PC comes from that folder too
                ReadState();
            }
        }

        void ModelsPage(FlowLayoutPanel col)
        {
            Heading(col, T("モデル", "Models"));
            var w = Width0;
            col.Controls.Add(Wrap(T("この PC と、つながっている PC の GPU で動かせるモデルです。上ほどおすすめです。速さは見込みです。",
                                    "Models for the GPUs of this PC and of the PCs it is linked with, best first. Speeds are estimates."), w, Body, Muted));
            Reading(col);
            if (state == null) return;
            ModelsFolder(col, w);
            var update = Row(Button(T("リストを新しくする", "Update the list"), false, (s, e) => UpdateCatalog()),
                             Button(T("モデルを追加…", "Add a model..."), false, (s, e) => AddModel()));
            update.Controls[1].Enabled = !addingModel;
            // Uncensored versions stay off the list until asked for; the one running now is listed anyway.
            var showUncensored = Settings.ShowUncensored;
            var running = server.Running ? CurrentId() : null;
            bool Hidden(Dictionary<string, object> m) =>
                !showUncensored && State.Tags(m).Contains("uncensored") && State.Str(m, "id") != running;
            var hiddenCount = state.Models.Count(Hidden);
            if (showUncensored || hiddenCount > 0)
                update.Controls.Add(Button(showUncensored ? T("Uncensored を隠す", "Hide uncensored")
                                                          : T($"Uncensored も表示（{hiddenCount}）", $"Show uncensored ({hiddenCount})"),
                                           false, (s, e) => SetShowUncensored(!showUncensored)));
            col.Controls.Add(update);
            // What the list is doing, on a line of its own below the buttons: beside them it ran past the right
            // edge of a narrow window and was cut off (the laptop, 2026-12-14).
            if (updatingCatalog)
            {
                update.Controls[0].Enabled = false;
                var busyNote = Wrap(CatalogNoteText(), w, Small, Muted);
                catalogNote = busyNote;
                busyNote.Margin = new Padding(0, Px(6), 0, 0);
                col.Controls.Add(busyNote);
            }
            if (addingModel)
            {
                var addNote = Wrap(T("追加するモデルのファイルを読んでいます…", "Reading the file of the model to add..."), w, Small, Muted);
                addNote.Margin = new Padding(0, Px(6), 0, 0);
                col.Controls.Add(addNote);
            }
            var list = Card();
            list.MinimumSize = new Size(w, 0);
            list.MaximumSize = new Size(w, 0);
            list.Margin = new Padding(0, Px(10), 0, Px(10));
            var table = new TableLayoutPanel
            {
                ColumnCount = 4,
                AutoSize = true,
                AutoSizeMode = AutoSizeMode.GrowAndShrink,
                BackColor = Surface,
                Width = w - Px(46),
                MinimumSize = new Size(w - Px(46), 0),
                Margin = new Padding(0),
            };
            table.ColumnStyles.Add(new ColumnStyle(SizeType.Percent, 100));
            table.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, Px(130)));
            table.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, Px(90)));
            table.ColumnStyles.Add(new ColumnStyle(SizeType.Absolute, Px(260)));
            table.CellPaint += (s, e) =>
            {
                if (e.Row > 0) using (var p = new Pen(Line)) e.Graphics.DrawLine(p, e.CellBounds.Left, e.CellBounds.Top, e.CellBounds.Right, e.CellBounds.Top);
            };
            void Head(string t) => table.Controls.Add(Label(t, Small, Muted));
            Head(T("モデル", "Model")); Head(T("速さ（見込み）", "Speed (est.)")); Head(T("大きさ", "Size")); Head("");
            var busy = server.Running || Held || afterLending != null;
            // "The higher, the better": the models that run here first, each part in the list's order.
            foreach (var m in state.Models.Where(x => !Hidden(x) && !removedIds.Contains(State.Str(x, "id"))).OrderBy(x => State.Flag(x, "fits") ? 0 : 1))
            {
                var id = State.Str(m, "id");
                var fits = State.Flag(m, "fits");
                var name = Column(0);
                name.Margin = new Padding(0, Px(12), 0, Px(12));
                name.Controls.Add(Label(State.Str(m, "name"), Bold, fits ? Ink : Muted));
                if (id == state.Best) name.Controls.Add(Label(T("おすすめ", "Recommended"), Small, Purple));
                if (id == HomeId() && HomeChosen) name.Controls.Add(Label(T("ホームの起動で動くモデル（前回選んだもの）", "Home's Start runs it (you chose it last)"), Small, Good));
                if (State.Flag(m, "new"))
                    name.Controls.Add(Label(T("新着・未検証（Hugging Face で人気の新しいモデル）", "New, not checked (popular on Hugging Face)"), Small, Gold));
                if (State.Tags(m).Contains("uncensored"))
                    name.Controls.Add(Label(T("Uncensored（拒否しないように変えた版。おすすめには選ばれません）",
                                              "Uncensored (changed not to refuse; never recommended)"), Small, Rose));
                if (State.Flag(m, "mine"))
                {
                    var repo = State.Str(m, "hf_repo");
                    name.Controls.Add(Label(T("自分で追加・未検証", "Added by you, not checked"), Small, DeepBlue));
                    // (a file of this PC, added where it is: its path instead of a repository)
                    name.Controls.Add(Wrap(repo.Length > 0 ? repo : State.Str(m, "local_file"), w - Px(560), Small, Muted));
                    if (repo.Length == 0 && !State.Flag(m, "downloaded"))
                        name.Controls.Add(Wrap(T("このファイルが見つかりません。動かしたときは、一覧から外して追加し直してください。",
                                                 "This file is no longer there. If it moved, take it off the list and add it again."), w - Px(560), Small, Bad));
                    var off = new LinkLabel
                    {
                        Text = T("一覧から外す", "Take off the list"),
                        Font = Small,
                        AutoSize = true,
                        LinkColor = Muted,
                        ActiveLinkColor = Ink,
                        BackColor = Color.Transparent,
                        Margin = new Padding(0, 0, 0, Px(4)),
                        Enabled = !(pull != null && pull.Id == id && pull.Running),
                    };
                    var shown = State.Str(m, "name");
                    off.LinkClicked += (s, e) => RemoveModel(id, shown);
                    name.Controls.Add(off);
                }
                name.Controls.Add(Wrap(fits ? Placement(m) : WhyNotFit(m), w - Px(560), Small, Muted));
                if (State.Flag(m, "downloaded") && State.Str(m, "hf_repo").Length > 0 && !(pull != null && pull.Id == id && pull.Running))
                {
                    // The disk is freed here (a 59 GiB model stayed until the user found its folder by hand). A link
                    // under the name: as a third thing beside 「ダウンロード済み」 and 「起動」 it was cut off at the right
                    // edge of the list (the laptop, 2026-12-14), and a slip of the hand next to 「起動」 costs a download.
                    var del = new LinkLabel
                    {
                        Text = T("ダウンロードしたファイルを削除", "Delete the downloaded file"),
                        Font = Small,
                        AutoSize = true,
                        LinkColor = Muted,
                        ActiveLinkColor = Ink,
                        BackColor = Color.Transparent,
                        Margin = new Padding(0, Px(2), 0, Px(4)),
                        Enabled = !server.Running && !deletingModel,
                    };
                    var shownName = State.Str(m, "name");
                    var gib = State.Num(m, "file_gib");
                    del.LinkClicked += (s, e) => DeleteModel(id, shownName, gib);
                    name.Controls.Add(del);
                }
                table.Controls.Add(name);
                var sp = Label(fits ? T($"{State.Num(m, "speed"):0.#} トークン/秒", $"{State.Num(m, "speed"):0.#} tokens/s") : "-", Body, fits ? Ink : Muted);
                sp.Margin = new Padding(0, Px(14), 0, 0);
                table.Controls.Add(sp);
                var size = Label(Gib(State.Num(m, "file_gib")), Body, fits ? Ink : Muted);
                size.Margin = new Padding(0, Px(14), 0, 0);
                table.Controls.Add(size);
                var act = Row();
                act.WrapContents = false;
                act.Margin = new Padding(0, Px(8), 0, Px(8));
                if (pull != null && pull.Id == id && pull.Running)
                {
                    var box = Column(0);
                    box.Margin = new Padding(0, 0, Px(10), 0);
                    var p = pull!;
                    LiveProgress(box, () => p.Total > 0 ? p.Done / p.Total : 0,
                        () => p.Total > 0 ? T($"{p.Done / p.Total:0%}　{TimeLeft(p.MinutesLeft)}", $"{p.Done / p.Total:0%}, {TimeLeft(p.MinutesLeft)}") : T("準備しています", "Preparing"), Px(130));
                    act.Controls.Add(box);
                    act.Controls.Add(Button(T("止める", "Stop"), false, (s, e) => pull?.Stop()));
                }
                else if (pull != null && pull.Id == id && pull.State == RunState.Failed && !State.Flag(m, "downloaded"))
                {
                    // (a failed download vanished from the list without a word: the reason was only in the log)
                    var box = Column(0);
                    box.Margin = new Padding(0, 0, Px(10), 0);
                    box.Controls.Add(Wrap(CauseText(Lines.FailureCause(pull.Log)) ?? T("ダウンロードが止まりました。理由はログに出ています。", "The download stopped. The log shows why."),
                                          Px(250), Small, Bad));
                    act.Controls.Add(box);
                    var again = Button(T("続きから", "Resume"), false, (s, e) => StartPull(id));
                    act.Controls.Add(again);
                }
                else if (fits && State.Flag(m, "downloaded"))
                {
                    var done = Label(T("ダウンロード済み", "Downloaded"), Small, Good);
                    done.Margin = new Padding(0, Px(13), Px(10), 0);
                    act.Controls.Add(done);
                    var b = Button(T("起動", "Start"), true, (s, e) => StartChosen(id));
                    b.Enabled = !busy;
                    act.Controls.Add(b);
                }
                else if (fits && State.Str(m, "hf_repo").Length > 0)
                {
                    var b = Button(T("ダウンロード", "Download"), false, (s, e) => StartPull(id));
                    b.Enabled = pull == null || !pull.Running;
                    act.Controls.Add(b);
                }
                else if (State.Flag(m, "downloaded"))
                {
                    var done = Label(T("ダウンロード済み", "Downloaded"), Small, Muted);
                    done.Margin = new Padding(0, Px(13), Px(10), 0);
                    act.Controls.Add(done);
                }
                table.Controls.Add(act);
            }
            list.Controls.Add(table);
            col.Controls.Add(list);
            col.Controls.Add(Label(T($"保存先: {state.ModelsDir}", $"Saved in {state.ModelsDir}"), Small, Muted));
        }

        // plan.make_plan: "NAME does not fit: it needs about 59.0 GiB of weights plus KV cache, and the GPUs and RAM offer 48.2 GiB"
        static readonly System.Text.RegularExpressions.Regex notFit =
            new System.Text.RegularExpressions.Regex(@"needs about (?<need>[\d.]+) GiB of weights.* offer (?<have>[\d.]+) GiB");

        /// <summary>Why a model is not on this PC's list of runnable ones: how much it needs and what the GPUs and RAM give
        /// (the list said only "Does not fit on this PC").</summary>
        static string WhyNotFit(Dictionary<string, object> m)
        {
            var g = notFit.Match(State.Str(m, "error"));
            if (!g.Success) return T("この PC には入りません", "Does not fit on this PC");
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            var need = double.Parse(g.Groups["need"].Value, inv);
            var have = double.Parse(g.Groups["have"].Value, inv);
            return T($"この PC には入りません: 重みだけで約 {need:0.#} GiB 要りますが、GPU と RAM で使えるのは {have:0.#} GiB です（ほかの PC とつなぐと入ることがあります）",
                     $"Does not fit on this PC: its weights alone need about {need:0.#} GiB, the GPUs and RAM give {have:0.#} GiB (linking other PCs may make it fit)");
        }

        /// <summary>The link under Home's Start that forgets the chosen model, so that Start runs the recommended one again.</summary>
        Control BackToRecommended(string bestName)
        {
            var link = new LinkLabel
            {
                Text = T($"おすすめのモデルに戻す（{bestName}）", $"Back to the recommended model ({bestName})"),
                Font = Small,
                AutoSize = true,
                LinkColor = Muted,
                ActiveLinkColor = Ink,
                BackColor = Color.Transparent,
                Margin = new Padding(0, Px(6), 0, Px(4)),
            };
            link.LinkClicked += (s, e) =>
            {
                try { Settings.HomeModel = null; }
                catch (Exception x) { AppendLog("[app] could not save the setting: " + x.Message); }
                UpdateTray();
                Render();
            };
            return link;
        }

        /// <summary>How the model is placed, in plain words: "GPU 3 枚 ・ 一部の層は CPU".</summary>
        static string Placement(Dictionary<string, object> m)
        {
            if (!(m.TryGetValue("layout", out var v) && v is Dictionary<string, object> l)) return State.Str(m, "placement");
            var parts = new List<string>();
            var gpus = (int)State.Num(l, "gpus");
            var cpu = (int)State.Num(l, "cpu_layers");
            if (gpus == 0) parts.Add(T("GPU なし、CPU だけで動かします", "CPU only, no GPU"));
            else
            {
                parts.Add(T($"GPU {gpus} 枚", $"{gpus} GPU{(gpus > 1 ? "s" : "")}"));
                if (cpu > 0) parts.Add(T($"{cpu} 層は CPU", $"{cpu} layers on the CPU"));
            }
            if (l.TryGetValue("experts_on_gpu", out var e) && e != null)
            {
                var f = State.Num(l, "experts_on_gpu");
                parts.Add(f >= 0.995 ? T("エキスパートはすべて GPU", "all experts on the GPUs")
                          : f < 0.005 ? T("エキスパートはすべて CPU", "all experts on the CPU")
                          : T($"エキスパートの {f:0%} を GPU、残りは CPU", $"{f:0%} of the experts on the GPUs, the rest on the CPU"));
            }
            if (State.Str(l, "kv") != "f16" && State.Str(l, "kv").Length > 0) parts.Add(T("会話の記憶を圧縮", "compressed chat memory"));
            if (State.Flag(l, "there")) parts.Add(T("別の PC で動かします", "runs on the other PC"));
            else if (l.TryGetValue("faster_there", out var t) && t != null)
                parts.Add(T($"別の PC だけで動かすと約 {State.Num(l, "faster_there"):0.#} トークン/秒", $"about {State.Num(l, "faster_there"):0.#} tokens/s on the other PC alone"));
            return string.Join(T(" ・ ", " · "), parts);
        }

        void LinkPage(FlowLayoutPanel col)
        {
            Heading(col, T("つながる PC", "Other PCs"));
            var w = Width0;
            var inner = w - Px(48);

            var card = Card();
            card.MinimumSize = new Size(w, 0);
            card.MaximumSize = new Size(w, 0);
            card.Controls.Add(Label(T("この PC の役割", "What this PC does"), H2));
            card.Controls.Add(Wrap(T("自動: モデルを動かしていない間は GPU をほかの PC に貸し、ここで起動するとメインになります。メイン: 貸しません。GPU を貸す: 貸すだけです。",
                                     "Auto: lends the GPUs to other PCs while no model runs here, and becomes the main PC when you start one here. Main: never lends. Lend GPUs: only lends."), inner, Body, Muted));
            card.Controls.Add(Row(
                Button(T("自動", "Auto"), role == "auto", (s, e) => SetRole("auto")),
                Button(T("メイン", "Main"), role == "main", (s, e) => SetRole("main")),
                Button(T("GPU を貸す", "Lend GPUs"), role == "lend", (s, e) => SetRole("lend"))));
            if (worker.InUse)
                card.Controls.Add(Status(T($"{string.Join(", ", worker.Users.Select(worker.NameOf))} がこの PC の GPU を使っています", $"{string.Join(", ", worker.Users.Select(worker.NameOf))} is using this PC's GPUs"), Purple));
            else if (worker.Running)
                card.Controls.Add(Status(worker.State == RunState.Ready ? T("貸せます。同じネットワークの PC から見つけられます。", "Ready to lend: PCs on the network can find this PC.") : T("準備しています…", "Getting ready…"), Good));
            else if (server.Running && Lends)
                card.Controls.Add(Label(T("ここでモデルを動かしている間は貸しません。止めると、また貸せるようになります。", "While a model runs here, the GPUs are not lent. Once it stops, they are again."), Small, Muted));
            else if (worker.State == RunState.Failed && worker.LastError.Length > 0)
                card.Controls.Add(Wrap(worker.LastError, inner, Small, Bad));
            if (role == "main" && worker.InUse)
                card.Controls.Add(Wrap(T("貸すのをやめると、その PC のモデルは止まります。", "Stopping the lending ends that PC's model."), inner, Small, Bad));
            col.Controls.Add(card);

            // Why other PCs cannot reach this one, when the worker found a reason.
            foreach (var note in worker.Notes)
            {
                var c = Card(Notice, NoticeLine);
                c.MinimumSize = new Size(w, 0);
                c.MaximumSize = new Size(w, 0);
                c.Controls.Add(Label(T("ほかの PC からこの PC に届きません", "Other PCs cannot reach this PC"), Bold));
                var isPublic = note.IndexOf(" as public", StringComparison.Ordinal) >= 0;
                c.Controls.Add(Wrap(isPublic
                    ? T("Windows がこのネットワークを「パブリック」として扱っています。家の LAN なら、Windows の設定 > ネットワークとインターネット で、このネットワークを「プライベート ネットワーク」にしてください。",
                        "Windows treats this network as public. On a home LAN, make it a private network in Settings > Network & internet.")
                    : T("Windows ファイアウォールが Python への接続を止めています。「ファイアウォールによるアプリケーションの許可」で、Python の「プライベート」にチェックを入れてください。",
                        "Windows Firewall blocks connections to Python. Under Allow an app through firewall, tick Private for Python."), inner, Body, Ink));
                c.Controls.Add(Wrap(note, inner, Small, Muted));
                col.Controls.Add(c);
            }

            foreach (var a in worker.Asking)
            {
                var ask = Card(Notice, NoticeLine);
                ask.MinimumSize = new Size(w, 0);
                ask.MaximumSize = new Size(w, 0);
                ask.Controls.Add(Label(T("ほかの PC がこの PC の GPU を使おうとしています", "Another PC asks to use this PC's GPUs"), Bold));
                ask.Controls.Add(Label($"{a.Key}  ({a.Value})", Body, Muted));
                var address = a.Value;
                ask.Controls.Add(Row(
                    Button(T("許可する", "Allow"), true, (s, e) => worker.Allow(address)),
                    Button(T("断る", "Refuse"), false, (s, e) => worker.Deny(address))));
                ask.Controls.Add(Label(T("許可した PC も断った PC も覚えておき、次からは聞きません。", "Allowed and refused PCs are remembered and not asked about again."), Small, Muted));
                col.Controls.Add(ask);
            }

            var linked = worker.Linked;
            if (linked.Length > 0)
            {
                Section(col, T("自動でつないだ PC", "PCs linked without asking"));
                var c = Card();
                c.MinimumSize = new Size(w, 0);
                c.MaximumSize = new Size(w, 0);
                c.Controls.Add(Wrap(T("同じ家の LAN（プライベート）か、同じ Tailscale のアカウントの PC です。この PC の GPU を使えます。",
                                      "PCs on the same private home LAN or the same Tailscale account. They may use this PC's GPUs."), inner, Small, Muted));
                foreach (var a in linked)
                {
                    var address = a.Value;
                    var line = Row(Label($"{a.Key}  ({a.Value})", Body), Button(T("断る", "Refuse"), false, (s, e) => worker.Deny(address)));
                    line.WrapContents = false;
                    c.Controls.Add(line);
                }
                col.Controls.Add(c);
            }

            // How PCs are let in, and whether this app opens when Windows starts.
            var how = Card();
            how.MinimumSize = new Size(w, 0);
            how.MaximumSize = new Size(w, 0);
            how.Controls.Add(Label(T("つなぎ方", "How PCs link"), H2));
            var trust = Settings.TrustLan;
            how.Controls.Add(Label(T("家の LAN の PC は、許可を押さずにつなぐ", "Link PCs on the home LAN without asking"), Bold));
            how.Controls.Add(Wrap(T("Windows で「プライベート」にしたネットワークの、同じ LAN の PC だけです。「パブリック」のネットワーク（お店や学校など）では、今までどおり許可を聞きます。",
                                    "Only PCs on the same LAN, on a network Windows treats as private. On a public network (shops, schools) the app still asks."), inner, Small, Muted));
            how.Controls.Add(Row(
                Button(T("つなぐ", "On"), trust, (s, e) => SetTrustLan(true)),
                Button(T("毎回聞く", "Ask"), !trust, (s, e) => SetTrustLan(false))));
            if (Settings.FortissimoOffered)
            {
                var lend = Settings.LendRam;
                var lendTitle = Label(T("GPU を貸すとき、RAM も貸す", "Lend this PC's RAM too, with its GPUs"), Bold);
                lendTitle.Margin = new Padding(0, Px(14), 0, 0);
                how.Controls.Add(lendTitle);
                how.Controls.Add(Wrap(T("フォルティッシモモードのメイン PC が、この PC の RAM にもモデルの層を置けるようになります。その層はこの PC の CPU が計算します。切り替えるとすぐに貸し直します（試験段階）。",
                                        "A main PC in Fortissimo mode may then keep layers of its model in this PC's RAM; this PC's CPU computes them. Lending starts again with it as soon as you switch (experimental)."), inner, Small, Muted));
                how.Controls.Add(Row(
                    Button(T("貸す", "On"), lend, (s, e) => SetLendRam(true)),
                    Button(T("貸さない", "Off"), !lend, (s, e) => SetLendRam(false))));
                if (worker.Stale && worker.InUse)
                    how.Controls.Add(Wrap(T("ほかの PC がこの PC の GPU を使っているので、使い終わってから貸し直します。",
                                            "Another PC is using this PC's GPUs: lending starts again with this setting when it is done."), inner, Small, Purple));
            }
            var atSignIn = Settings.OpenAtSignIn;
            var signIn = Label(T("Windows にサインインしたら、このアプリを開く", "Open this app when I sign in to Windows"), Bold);
            signIn.Margin = new Padding(0, Px(14), 0, 0);
            how.Controls.Add(signIn);
            how.Controls.Add(Wrap(T("通知領域のアイコンだけで開きます。PC をつけるだけで、ほかの PC から見つけられるようになります。",
                                    "It opens as the icon in the notification area only, so other PCs find this one as soon as it is on."), inner, Small, Muted));
            how.Controls.Add(Row(
                Button(T("開く", "On"), atSignIn, (s, e) => SetOpenAtSignIn(true)),
                Button(T("開かない", "Off"), !atSignIn, (s, e) => SetOpenAtSignIn(false))));
            col.Controls.Add(how);

            if (LendOnly) return;
            Section(col, T("GPU を貸している PC", "PCs that lend their GPUs"));
            Reading(col);
            if (state == null) return;
            var list = new FlowLayoutPanel { AutoSize = true, AutoSizeMode = AutoSizeMode.GrowAndShrink, MaximumSize = new Size(w + Px(14), 0), Margin = new Padding(0), BackColor = Color.Transparent };
            var cardW = Px(310);
            var id = CurrentId();
            var map = new GpuMap(state, Stages(id != null ? state.Model(id) : null));
            foreach (var wk in state.Workers)
            {
                var c = Card();
                c.MinimumSize = new Size(cardW, 0);
                c.MaximumSize = new Size(cardW, 0);
                c.Controls.Add(Label(State.Str(wk, "name"), H2));
                c.Controls.Add(Label(State.Str(wk, "endpoint"), Small, Muted));
                // This worker's cards in the GPU list (same endpoint), in order: their colors.
                var endpoint = State.Str(wk, "endpoint");
                var mine = state.Gpus.Select((g, i) => (g, i)).Where(x => State.Str(x.g, "endpoint") == endpoint).Select(x => x.i).ToList();
                var k = 0;
                foreach (var g in (wk.TryGetValue("gpus", out var gv) && gv is object[] arr ? arr : new object[0]).OfType<Dictionary<string, object>>())
                {
                    var color = k < mine.Count ? map.Color(mine[k]) : Idle;
                    k++;
                    var line = Row(new Dot(color) { Margin = new Padding(0, Px(5), Px(6), 0) }, Label($"{ShortGpu(State.Str(g, "name"))}  {Gib(State.Num(g, "vram_gib"))}", Body));
                    line.WrapContents = false;
                    line.Margin = new Padding(0, Px(2), 0, 0);
                    c.Controls.Add(line);
                }
                // Its GPUEnsemble version: one older than this PC's may run another llama.cpp, whose RPC does not match
                var theirs = State.Str(wk, "version");
                // (a PC that has not let this one in yet does not say its version)
                var said = State.Flag(wk, "allowed") && !State.Flag(wk, "this_pc") && state.AppVersion.Length > 0;
                var older = said && Older(theirs, state.AppVersion);
                if (said)
                    c.Controls.Add(Label(theirs.Length > 0 ? $"GPUEnsemble {theirs}" : T("GPUEnsemble 0.1.5 以前", "GPUEnsemble 0.1.5 or older"),
                                         Small, older ? Bad : Muted));
                if (older)
                    c.Controls.Add(Wrap(T($"この PC（{state.AppVersion}）より古い版です。うまくつながらないときは、その PC も同じ版にしてください。",
                                          $"Older than this PC's ({state.AppVersion}). If linking fails, update that PC to the same version."), cardW - Px(46), Small, Bad));
                if (State.Flag(wk, "this_pc"))
                    c.Controls.Add(Label(T("この PC 自身（直接使います）", "This PC itself (used directly)"), Small, Muted));
                else if (State.Flag(wk, "allowed"))
                    c.Controls.Add(Status(T("つながっています", "Linked"), Good));
                else
                    c.Controls.Add(Wrap(T("まだ許可されていません。その PC のアプリで「許可する」を押してから、もう一度さがしてください。",
                                          "Not allowed yet: press Allow on that PC, then look again."), cardW - Px(46), Small, Bad));
                list.Controls.Add(c);
            }
            var add = Card(border: Line2);
            add.MinimumSize = new Size(cardW, 0);
            add.MaximumSize = new Size(cardW, 0);
            add.Controls.Add(Label(T("ほかの PC を足す", "Add another PC"), H2));
            add.Controls.Add(Wrap(T("その PC にもこのアプリを入れて開くと、ここに出てきます（役割が「自動」か「GPU を貸す」のとき）。別の場所の PC は、両方を Tailscale の同じアカウントにつなぎます。",
                                    "Install this app there too and open it; it shows up here (with Auto or Lend GPUs). For a PC at another place, sign both PCs in to the same Tailscale account."), cardW - Px(46), Small, Muted));
            add.Controls.Add(Row(Button(T("もう一度さがす", "Look again"), false, (s, e) => ReadState())));
            // A PC that a broadcast does not reach (another subnet, a guest Wi-Fi, a second router): by its address
            add.Controls.Add(Wrap(T("見つからないときは、その PC の IP アドレス（例: 192.168.1.20）か PC 名を入れて追加します。",
                                    "Not found? Add it by its IP address (e.g. 192.168.1.20) or PC name."), cardW - Px(46), Small, Muted));
            var box = new TextBox { Width = cardW - Px(150), Font = Body, BackColor = Ui.Theme.Ground, ForeColor = Ink };
            var addBtn = Button(T("追加", "Add"), false, (s, e) => AddAddress(box.Text));
            box.KeyDown += (s, e) => { if (e.KeyCode == Keys.Enter) { e.SuppressKeyPress = true; AddAddress(box.Text); } };
            add.Controls.Add(Row(box, addBtn));
            foreach (var a in Settings.PcAddresses())
            {
                var addr = a;
                var off = new LinkLabel { Text = T($"{addr}（外す）", $"{addr} (remove)"), Font = Small, AutoSize = true, LinkColor = Muted,
                                          ActiveLinkColor = Ink, BackColor = Color.Transparent, Margin = new Padding(0, Px(4), 0, 0) };
                off.LinkClicked += (s, e) => { Settings.RemovePcAddress(addr); ReadState(); };
                add.Controls.Add(off);
            }
            list.Controls.Add(add);
            col.Controls.Add(list);
        }

        /// <summary>Whether version <paramref name="theirs"/> ("" = before 0.1.6, which did not say) is older than <paramref name="mine"/>.</summary>
        static bool Older(string theirs, string mine)
        {
            if (mine.Length == 0) return false;
            if (theirs.Length == 0) return true;
            return System.Version.TryParse(theirs.Split('-')[0], out var a) && System.Version.TryParse(mine.Split('-')[0], out var b) && a < b;
        }

        void AddAddress(string text)
        {
            var address = text.Trim();
            if (state == null || address.Length == 0) return;
            if (!System.Text.RegularExpressions.Regex.IsMatch(address, @"^[A-Za-z0-9.\-:\[\]]{1,253}$"))
            {
                MessageBox.Show(this, T("IP アドレスか PC 名を入れてください（例: 192.168.1.20）。", "Type an IP address or a PC name (e.g. 192.168.1.20)."), "GPUEnsemble");
                return;
            }
            try { Settings.AddPcAddress(address); }
            catch (Exception x) { AppendLog("[app] could not save the address: " + x.Message); return; }
            AppendLog("[link] look for a PC at " + address);
            ReadState();
        }

        /// <summary>A newer GPUEnsemble is out (the app said nothing: viewers wrote from versions weeks old).</summary>
        void NewVersion(FlowLayoutPanel col, int w, Dictionary<string, object> latest)
        {
            var c = Card(Notice, NoticeLine);
            c.MinimumSize = new Size(w, 0);
            c.MaximumSize = new Size(w, 0);
            var version = State.Str(latest, "version");
            var url = State.Str(latest, "url");
            c.Controls.Add(Label(T($"新しい版 {version} が出ています", $"GPUEnsemble {version} is out"), Bold));
            var current = State.Str(latest, "current");
            c.Controls.Add(Wrap(T($"いまの版は {current} です。新しい版の zip を展開したら、このフォルダの data\\models を新しいほうの data に移すと、モデルをダウンロードし直さずに済みます。",
                                  $"This is {current}. After unzipping the new version, move data\\models from this folder into the new one's data folder to keep the downloaded models."),
                                w - Px(48), Small, Muted));
            c.Controls.Add(Row(Button(T("ダウンロードのページを開く", "Open the download page"), false, (s, e) =>
            {
                try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
                catch (Exception x) { MessageBox.Show(this, x.Message, "GPUEnsemble"); }
            })));
            col.Controls.Add(c);
        }

        /// <summary>
        /// The first start's question: what this PC does. Nothing is lent before the user answers, so that a newly
        /// installed app never offers this PC's GPUs to other PCs on its own.
        /// </summary>
        void RoleQuestion(FlowLayoutPanel col, int w)
        {
            var c = Card(Notice, NoticeLine);
            c.MinimumSize = new Size(w, 0);
            c.MaximumSize = new Size(w, 0);
            var inner = w - Px(48);
            c.Controls.Add(Label(T("この PC の役割を選んでください", "Choose what this PC does"), H2));
            c.Controls.Add(Wrap(T("自動（おすすめ）: モデルを動かしていない間は、この PC の GPU を同じネットワークのほかの PC に貸し、ここで起動するとメインになります。メイン: 貸しません。GPU を貸す: 貸すだけです。あとで「つながる PC」で変えられます。",
                                  "Auto (recommended): while no model runs here, this PC lends its GPUs to other PCs on the network, and becomes the main PC when you start a model here. Main: never lends. Lend GPUs: only lends. You can change it later on the Other PCs page."), inner, Body, Muted));
            c.Controls.Add(Row(
                Button(T("自動", "Auto"), true, (s, e) => SetRole("auto")),
                Button(T("メイン", "Main"), false, (s, e) => SetRole("main")),
                Button(T("GPU を貸す", "Lend GPUs"), false, (s, e) => SetRole("lend"))));
            col.Controls.Add(c);
        }

        void SetRole(string chosen)
        {
            role = chosen;
            try { Settings.Role = chosen; } catch (Exception e) { AppendLog("[app] could not save the role: " + e.Message); }
            if (chosen == "main") worker.Stop();
            else if (!server.Running && !worker.Running) worker.Start();
            ReadState();
            Render();
        }

        /// <summary>The engine's English role of a team member, as the pages show it.</summary>
        static string RoleName(Dictionary<string, object> m)
        {
            if (State.Flag(m, "conductor")) return T("指揮者", "Conductor");
            // A running team (monitor) gives the role as its label (「一般」) and, since 0.1.7, the key as role_key:
            // its member name ("general") was shown in English on the running card (the E5, 2026-12-15).
            var key = State.Str(m, "role_key");
            switch (key.Length > 0 ? key : State.Str(m, "role"))
            {
                case "code": case "コード": return T("コード担当", "Code");
                case "reasoning": case "推論・計算": return T("推論・計算担当", "Reasoning");
                case "general": case "一般": return T("一般担当", "General");
                case "drawing": case "図面・図": return T("図面担当", "Drawing");
                case "video": case "動画": return T("動画係", "Video");
                case "image": case "画像": return T("画像係", "Pictures");
                default: return State.Str(m, "name");
            }
        }

        /// <summary>Conductor mode, stopped: the team the start button would run, one member per line.</summary>
        void TeamPlan(Control card, int inner)
        {
            var members = state!.TeamMembers.ToList();
            var hand = state.TeamManual;
            card.Controls.Add(Label(hand ? T("コンチェルトモードの担当（手動）", "Concerto mode team (chosen by hand)") : T("コンチェルトモードの担当", "Concerto mode team"), Small, Muted));
            var blocker = TeamBlocker();
            if (hand && (members.Count == 0 || blocker.Length > 0))
            {
                foreach (var m in members) card.Controls.Add(Wrap($"{RoleName(m)}  {State.Str(m, "model_name")}", inner, Body, Says(m, "problems").Any() ? Bad : Ink));
                card.Controls.Add(Wrap(blocker + T(" 下の GPU カードで担当とモデルを選べます。", " Choose the roles and models on the GPU cards below."), inner, Body, Bad));
                var start = Button(T("起動", "Start"), true, (s, e) => { });
                start.Enabled = false;
                card.Controls.Add(Row(start, Button(T("自動の担当に戻す", "Back to the automatic team"), false, (s, e) => SetManualTeam(false))));
                return;
            }
            if (members.Count == 0)
            {
                card.Controls.Add(Wrap(T("このカードの組み合わせでは担当を組めませんでした: ", "No team fits these cards: ") + NoteText(state.TeamError), inner, Body, Muted));
                return;
            }
            foreach (var m in members)
            {
                var where = string.Join(" + ", ((object[]?)(m.TryGetValue("gpus", out var g) ? g : null) ?? new object[0]).Select(x => ShortGpu(Convert.ToString(x) ?? "")));
                if (!State.Flag(m, "here")) where += T($"（{PcName(State.Str(m, "pc"))}）", $" ({PcName(State.Str(m, "pc"))})");
                var role = State.Str(m, "role");
                var media = role == "video" || role == "image";
                var what = media
                    ? (role == "video" ? T("動画を作ります", "makes videos") : T("画像を作ります", "makes pictures"))
                      + (State.Num(m, "download_gib") > 0 ? T($"（初回は {Gib(State.Num(m, "download_gib"))} をダウンロード）", $" (downloads {Gib(State.Num(m, "download_gib"))} the first time)") : "")
                    : $"{T("見込み", "est.")} {State.Num(m, "speed"):0} {T("トークン/秒", "tokens/s")}"
                      + (State.Num(m, "download_gib") > 0 ? T($"（初回は {Gib(State.Num(m, "download_gib"))} をダウンロード）", $" (downloads {Gib(State.Num(m, "download_gib"))} the first time)") : "");
                var line = Row(
                    Label(RoleName(m), State.Flag(m, "conductor") ? Bold : Body, State.Flag(m, "conductor") ? Gold : Ink),
                    Label($"{State.Str(m, "model_name")} ・ {where} ・ {what}", Small, Muted));
                line.WrapContents = true;
                line.Margin = new Padding(0, Px(4), 0, 0);
                card.Controls.Add(line);
            }
            card.Controls.Add(Wrap(hand
                ? T("下の GPU カードで選んだ担当とモデルで動かします。", "Runs the roles and models chosen on the GPU cards below.")
                  + string.Concat(members.SelectMany(m => Says(m, "warnings")).Take(1).Select(w => T(" 注意: ", " Note: ") + WarningText(w, members.First(m => Says(m, "warnings").Contains(w)))))
                : T("カードごとに別のモデルを動かし、指揮者が質問を担当に振り分けます。動画係はいちばん強いカードに置き、指揮者は残りのカードを束ねることもあります。この PC のカードには、ダウンロード済みのモデルを優先して選んでいます。",
                    "Each card runs a model of its own; the conductor hands questions to the others. The video member gets the strongest card, and the conductor may join the cards left. This PC's cards get downloaded models first."),
                inner, Small, Muted));
            var better = state.TeamBetter.ToList();
            if (better.Count > 0)
            {
                var head = Label(T("もっと良い候補（未ダウンロード）", "Better models (not downloaded)"), Small, Gold);
                head.Margin = new Padding(0, Px(10), 0, 0);
                card.Controls.Add(head);
                foreach (var b in better)
                {
                    var who = State.Flag(b, "conductor") ? T("指揮者", "Conductor") : State.Str(b, "name");
                    card.Controls.Add(Wrap($"{who}: {State.Str(b, "model_name")} ・ {T("見込み", "est.")} {State.Num(b, "speed"):0} {T("トークン/秒", "tokens/s")} ・ {Gib(State.Num(b, "file_gib"))}"
                                           + T($"（今は {State.Str(b, "instead_of_name")}）", $" (now {State.Str(b, "instead_of_name")})"), inner, Small, Muted));
                }
            }
            var download = better.Sum(b => State.Num(b, "file_gib"));
            card.Controls.Add(Row(
                Button(T("起動", "Start"), true, (s, e) => { server.BestTeam = false; StartServer(null); }),
                better.Count > 0
                    ? Button(T($"良い候補で起動（{Gib(download)} をダウンロード）", $"Start with the better models (downloads {Gib(download)})"), false, (s, e) => { server.BestTeam = true; StartServer(null); })
                    : Button(T("ログを見る", "Show log"), false, (s, e) => Show(Page.Log))));
        }

        /// <summary>Conductor mode, running: what each member does now, from the monitor.</summary>
        (string, bool) TeamNowText()
        {
            var m = monitor.Last;
            if (m == null || !State.Flag(m, "running")) return (T("担当の様子を調べています…", "Reading the team…"), false);
            if (!m.TryGetValue("members", out var v) || !(v is object[] members))
                return (T("モニタが担当を見つけられません", "The monitor does not see the team"), false);
            var lines = new List<string>();
            foreach (var o in members.OfType<Dictionary<string, object>>())
            {
                string now;
                var task = State.Str(o, "task");
                if (task.Length > 0) now = T("頼まれた仕事: ", "working on: ") + (task.Length > 40 ? task.Substring(0, 40) + "…" : task);
                else if (State.Flag(o, "busy")) now = T("回答中", "answering");
                else if (State.Flag(o, "ready") || !State.Flag(o, "here")) now = T("待機中", "idle");
                else now = T("読み込み中", "loading");
                var speed = o.TryGetValue("speed", out var sp) && sp != null ? T($" ・ {SpeedText(State.Num(o, "speed"))} トークン/秒", $" · {SpeedText(State.Num(o, "speed"))} tokens/s") : "";
                var where = MemberWhere(m, o);
                lines.Add($"{RoleName(o)}  {State.Str(o, "model")}" + (where.Length > 0 ? T($"（{where}）", $" ({where})") : "") + $": {now}{speed}");
            }
            return (string.Join("\n", lines), false);
        }

        /// <summary>Ensemble or conductor mode for the next start, kept for the next starts.</summary>
        /// <summary>The choices under the Start button side by side, as columns, when the card is wide enough: one under
        /// the other they ran below the bottom of the window in its usual size (the context length's buttons were cut
        /// off). Each column is as wide as its share (its buttons on one line in the usual window, with the scroll bar
        /// shown). In a narrow window they stay one under the other.</summary>
        void Choices(Control card, int inner, List<(Action<Control, int> Add, int Share)> choices)
        {
            var gap = Px(28);
            var shares = Math.Max(1, choices.Sum(c => c.Share));
            var room = inner - gap * Math.Max(0, choices.Count - 1);
            var widths = choices.Select(c => room * c.Share / shares).ToList();
            if (choices.Count < 2 || widths.Min() < Px(220))
            {
                foreach (var choice in choices) choice.Add(card, inner);
                return;
            }
            var row = Row();
            row.WrapContents = false;
            row.Margin = new Padding(0);
            for (var i = 0; i < choices.Count; i++)
            {
                var colW = widths[i];
                var col = new FlowLayoutPanel
                {
                    FlowDirection = FlowDirection.TopDown,
                    WrapContents = false,
                    AutoSize = true,
                    AutoSizeMode = AutoSizeMode.GrowAndShrink,
                    MinimumSize = new Size(colW, 0),
                    MaximumSize = new Size(colW, 0),
                    Margin = new Padding(0, 0, i < choices.Count - 1 ? gap : 0, 0),
                    BackColor = Color.Transparent,
                };
                choices[i].Add(col, colW);
                foreach (Control c in col.Controls)
                    if (c is FlowLayoutPanel buttons) buttons.MaximumSize = new Size(colW, 0);  // the buttons wrap in the column
                row.Controls.Add(col);
            }
            card.Controls.Add(row);
        }

        void ModeChoice(Control card, int inner)
        {
            if (!Settings.ConcertoOffered && !Settings.FortissimoOffered) return;  // this version offers neither (preview.py)
            var on = Settings.Conductor;
            var loud = Settings.Fortissimo;
            var title = Label(T("動かし方", "How to run"), Bold);
            title.Margin = new Padding(0, Px(14), 0, 0);
            card.Controls.Add(title);
            card.Controls.Add(Wrap(on
                ? T("コンチェルト: カードごとに別のモデルを動かし、指揮者がほかのモデルに仕事を振り分けます（試験段階）。",
                    "Concerto: each card runs a model of its own, and the conductor hands work to the others (experimental).")
                : loud
                ? T("フォルティッシモ: ほかの PC の RAM とこの PC のドライブも使って、載るいちばん大きいモデルを動かします。遅くなります（試験段階）。",
                    "Fortissimo: the largest model that fits, with other PCs' RAM and this PC's drive as well. Slow (experimental).")
                : T("アンサンブル: 1 つの大きなモデルを GPU に分けて載せます。",
                    "Ensemble: one large model is split over the GPUs."), inner, Small, Muted));
            var buttons = new List<Control> { Button(T("アンサンブル", "Ensemble"), !on && !loud, (s, e) => SetMode(null)) };
            if (Settings.ConcertoOffered) buttons.Add(Button(T("コンチェルト", "Concerto"), on, (s, e) => SetMode("conductor")));
            if (Settings.FortissimoOffered) buttons.Add(Button(T("フォルティッシモ", "Fortissimo"), loud, (s, e) => SetMode("fortissimo")));
            card.Controls.Add(Row(buttons.ToArray()));
        }

        /// <summary>Concerto mode: whether the team has a video member (<see cref="Settings.Video"/>), kept for the next starts.</summary>
        void VideoChoice(Control card, int inner)
        {
            if (!Settings.Conductor) return;
            var on = Settings.Video;
            var title = Label(T("動画係", "Video member"), Bold);
            title.Margin = new Padding(0, Px(14), 0, 0);
            card.Controls.Add(title);
            card.Controls.Add(Wrap(T("カードを 1 枚、動画を作る係にします。そのカードで動けば MiniMax H3（音声付き）、動かなければ Wan 2.2 5B を選びます。8 GB のカードでも動きます。",
                                     "One card makes videos. MiniMax H3 (with sound) where the card runs it, else Wan 2.2 5B. 8 GB cards work too."),
                                   inner, Small, Muted));
            card.Controls.Add(Row(
                Button(T("オン", "On"), on, (s, e) => SetVideo(true)),
                Button(T("オフ", "Off"), !on, (s, e) => SetVideo(false))));
            if (!on && !Settings.HandTeam) return;  // no video member to set a length for
            var lengthTitle = Label(T("動画の長さの上限", "Longest video"), Bold);
            lengthTitle.Margin = new Padding(0, Px(10), 0, 0);
            card.Controls.Add(lengthTitle);
            card.Controls.Add(Wrap(T("チャットで「10 秒で」のように頼んだときの最長です。長いほど作るのに時間がかかります（ほぼ長さに比例）。MiniMax H3 は 5 秒を超えると音が悪くなることがあります（試験段階）。",
                                     "The longest clip when you ask for a length in the chat (\"10 seconds\"). Longer clips take longer to make (about in proportion). MiniMax H3's sound may get worse past 5 s (experimental)."),
                                   inner, Small, Muted));
            var chosen = Settings.VideoSeconds ?? Settings.VideoLengths[0];
            card.Controls.Add(Row(Settings.VideoLengths.Select(n =>
                Button(T(n + " 秒", n + " s"), n == chosen, (s, e) => SetVideoSeconds(n))).ToArray()));
        }

        void SetVideoSeconds(int seconds)
        {
            try { Settings.VideoSeconds = seconds; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            Render();  // used from the next start
        }

        /// <summary>Concerto mode: whether the team has a picture member (<see cref="Settings.Image"/>), kept for the next starts.</summary>
        void ImageChoice(Control card, int inner)
        {
            if (!Settings.Conductor) return;
            var on = Settings.Image;
            var title = Label(T("画像係", "Picture member"), Bold);
            title.Margin = new Padding(0, Px(14), 0, 0);
            card.Controls.Add(title);
            card.Controls.Add(Wrap(T("カードを 1 枚、画像を作る係にします（Z-Image Turbo）。この PC のいちばん小さいカードを使います。",
                                     "One card makes pictures (Z-Image Turbo), this PC's smallest."),
                                   inner, Small, Muted));
            card.Controls.Add(Row(
                Button(T("オン", "On"), on, (s, e) => SetImage(true)),
                Button(T("オフ", "Off"), !on, (s, e) => SetImage(false))));
        }

        void SetImage(bool on)
        {
            try { Settings.Image = on; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            ReadState();  // the team with (or without) the picture member
            Render();
        }

        void SetVideo(bool on)
        {
            try { Settings.Video = on; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            ReadState();  // the team with (or without) the video member
            Render();
        }

        /// <summary>The mode of the next starts: null = ensemble, "conductor" or "fortissimo".</summary>
        void SetMode(string? mode)
        {
            try
            {
                if (mode == "fortissimo") Settings.Fortissimo = true;
                else Settings.Conductor = mode == "conductor";  // (one setting holds the mode: this clears Fortissimo too)
            }
            catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            if (mode == "fortissimo" && state?.FortissimoPick == null) ReadState();  // the model that mode would start
            Render();
        }

        void SetLendRam(bool on)
        {
            try { Settings.LendRam = on; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            RestartLending();  // the worker reads it only as it starts
            Render();
        }

        /// <summary>The boost switch under the Start button: off unless the user turns it on, kept for the next starts.</summary>
        void BoostChoice(Control card, int inner)
        {
            var boost = Settings.Boost;
            var title = Label(T("ブースト", "Boost"), Bold);
            title.Margin = new Padding(0, Px(14), 0, 0);
            card.Controls.Add(title);
            card.Controls.Add(Wrap(T("動かしている間、この PC の GPU のクロックを固定して、待ち時間に遅くならないようにします。起動のたびに Windows が管理者の確認を出します。消費電力が上がります。",
                                     "While the model runs, the clocks of this PC's GPUs are locked so that they do not slow down while they wait. Windows asks for administrator approval at each start. The GPUs draw more power."),
                                   inner, Small, Muted));
            card.Controls.Add(Row(
                Button(T("オン", "On"), boost, (s, e) => SetBoost(true)),
                Button(T("オフ", "Off"), !boost, (s, e) => SetBoost(false))));
        }

        void SetShowUncensored(bool on)
        {
            try { Settings.ShowUncensored = on; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            Render();
        }

        /// <summary>How much text the model takes in (its context): automatic unless the user picks a length, kept for the next starts.</summary>
        void ContextChoice(Control card, int inner)
        {
            var now = Settings.Context;
            var title = Label(T("コンテキストの長さ", "Context length"), Bold);
            title.Margin = new Padding(0, Px(14), 0, 0);
            card.Controls.Add(title);
            card.Controls.Add(Wrap(T("一度に読ませられる文章の量です。自動は、速さを落とさずにこの PC に入る一番長いものにします。長く選ぶと、GPU に入りきらない分が CPU に回って遅くなることがあります。",
                                     "How much text the model takes in at once. Auto picks the longest this PC holds without slowing down. A longer choice may move part of the model to the CPU, which is slower."),
                                   inner, Small, Muted));
            card.Controls.Add(Row(
                Button(T("自動", "Auto"), now == null, (s, e) => SetContext(null)),
                Button("32K", now == 32768, (s, e) => SetContext(32768)),
                Button("64K", now == 65536, (s, e) => SetContext(65536)),
                Button("128K", now == 131072, (s, e) => SetContext(131072))));
        }

        /// <summary>What runs a model that GPUEnsemble's own engine can run (the state's <c>own_engine</c>): the own engine
        /// unless the user picks llama.cpp, kept for the next starts.</summary>
        void EngineChoice(Control card, int inner)
        {
            var own = Settings.OwnEngine;
            var title = Label(T("エンジン", "Engine"), Bold);
            title.Margin = new Padding(0, Px(14), 0, 0);
            card.Controls.Add(title);
            card.Controls.Add(Wrap(T("このモデルは GPUEnsemble の Legato エンジン（ベータ）で動かせます。動かせなかったときは、自動で llama.cpp で起動します。",
                                     "GPUEnsemble's Legato engine (beta) can run this model. When it does not start, llama.cpp runs the model instead."),
                                   inner, Small, Muted));
            card.Controls.Add(Row(
                Button(T("Legato エンジン", "Legato engine"), own, (s, e) => SetOwnEngine(true)),
                Button("llama.cpp", !own, (s, e) => SetOwnEngine(false))));
        }

        void SetOwnEngine(bool on)
        {
            try { Settings.OwnEngine = on; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            Render();
        }

        void SetContext(int? tokens)
        {
            try { Settings.Context = tokens; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            Render();
        }

        /// <summary>Whether a model that can read pictures is started with its picture reader (<c>up --see</c>), so that
        /// pictures can be attached in the chat page; off unless the user turns it on, kept for the next starts.</summary>
        void SeeChoice(Control card, int inner)
        {
            var on = Settings.See;
            var title = Label(T("画像を読む", "Read pictures"), Bold);
            title.Margin = new Padding(0, Px(14), 0, 0);
            card.Controls.Add(title);
            card.Controls.Add(Wrap(T("このモデルは画像を読めます。オンにすると、チャット画面で画像を添付できます。画像を読む部品（1 GB 前後）がこの PC にまだなければ、最初にダウンロードします。GPU のメモリに余裕があれば部品も GPU に置きます。余裕がなければ CPU に置きます。答える速さはそのままで、画像を 1 枚読むのに十数秒ほどかかります（CPU の速さによります）。Legato エンジンではなく llama.cpp で動かします。",
                                     "This model can read pictures. When on, pictures can be attached in the chat page. Its picture reader (about 1 GB) is downloaded first when this PC does not have it yet. It goes on the GPU where there is room beside the model; otherwise it runs on the CPU: answers keep their speed, and each picture takes some 15 s to read (it depends on the CPU). llama.cpp runs the model, not the Legato engine."),
                                   inner, Small, Muted));
            card.Controls.Add(Row(
                Button(T("オン", "On"), on, (s, e) => SetSee(true)),
                Button(T("オフ", "Off"), !on, (s, e) => SetSee(false))));
        }

        void SetSee(bool on)
        {
            try { Settings.See = on; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            Render();
        }

        void SetBoost(bool on)
        {
            try { Settings.Boost = on; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            Render();
        }

        void SetTrustLan(bool on)
        {
            try { Settings.TrustLan = on; } catch (Exception e) { AppendLog("[app] could not save the setting: " + e.Message); }
            RestartLending();
            Render();
        }

        /// <summary>
        /// Starts the lending again with the new settings. While another PC uses these GPUs, stopping would end its
        /// model: then the worker starts again as soon as no PC uses them (the <c>worker.Changed</c> handler sees
        /// <see cref="WorkerService.Stale"/>). It starts again from that handler once the old one has ended, as
        /// a fixed wait could find it still running and leave the GPUs not lent.
        /// </summary>
        void RestartLending()
        {
            if (!worker.Running || worker.InUse || restartLending || afterLending != null) return;
            restartLending = true;
            worker.Stop();
        }

        void SetOpenAtSignIn(bool on)
        {
            try { Settings.OpenAtSignIn = on; }
            catch (Exception e) { MessageBox.Show(this, e.Message, "GPUEnsemble"); }
            Render();
        }

        // --- window and tray ---------------------------------------------------------------------

        public void BringBack() => ShowWindow();

        void ShowWindow()
        {
            Show();
            if (WindowState == FormWindowState.Minimized) WindowState = FormWindowState.Normal;
            Activate();
        }

        protected override void OnFormClosing(FormClosingEventArgs e)
        {
            if (!exiting && e.CloseReason == CloseReason.UserClosing && (server.Running || worker.Running || (pull?.Running ?? false)))
            {
                // Closing the window keeps the model (or the lending) running; the icon's menu ends it.
                e.Cancel = true;
                Hide();
                if (!told)
                {
                    told = true;
                    tray.ShowBalloonTip(5000, "GPUEnsemble",
                        T("動いたままです。止めるときは、通知領域のアイコンから「終了」を選びます。",
                          "Still running. To stop it, choose Exit from the icon in the notification area."), ToolTipIcon.Info);
                }
                return;
            }
            exiting = true;
            server.Stop();
            worker.Stop();
            pull?.Stop();
            tray.Visible = false;
            base.OnFormClosing(e);
        }

        void ExitApp()
        {
            exiting = true;
            Close();
        }
    }

    sealed class DoubleBufferedPanel : Panel
    {
        public DoubleBufferedPanel() { DoubleBuffered = true; }
    }

    /// <summary>A menu entry: a soft rounded box with a gradient dot when selected.</summary>
    sealed class NavItem : Control
    {
        bool selected, hover;

        public NavItem(string text)
        {
            Text = text;
            Height = Px(44);
            Margin = new Padding(0, 0, 0, Px(4));
            Cursor = Cursors.Hand;
            TabStop = true;
            SetStyle(ControlStyles.AllPaintingInWmPaint | ControlStyles.OptimizedDoubleBuffer | ControlStyles.UserPaint | ControlStyles.Selectable, true);
            AccessibleRole = AccessibleRole.PageTab;
            AccessibleName = text;
        }

        public bool Selected { get => selected; set { selected = value; Invalidate(); } }

        protected override void OnMouseEnter(EventArgs e) { hover = true; Invalidate(); base.OnMouseEnter(e); }
        protected override void OnMouseLeave(EventArgs e) { hover = false; Invalidate(); base.OnMouseLeave(e); }
        protected override void OnGotFocus(EventArgs e) { Invalidate(); base.OnGotFocus(e); }
        protected override void OnLostFocus(EventArgs e) { Invalidate(); base.OnLostFocus(e); }

        protected override void OnKeyDown(KeyEventArgs e)
        {
            if (e.KeyCode == Keys.Enter || e.KeyCode == Keys.Space) { OnClick(EventArgs.Empty); e.Handled = true; }
            base.OnKeyDown(e);
        }

        protected override void OnPaint(PaintEventArgs e)
        {
            var g = e.Graphics;
            g.Clear(Ui.Theme.Chrome);
            g.SmoothingMode = System.Drawing.Drawing2D.SmoothingMode.AntiAlias;
            if (selected || hover)
                using (var path = Round(new RectangleF(0, 0, Width - 1, Height - 1), Px(10)))
                using (var b = new SolidBrush(selected ? Soft : Hover)) g.FillPath(b, path);
            var d = Px(8);
            var dot = new RectangleF(Px(14), (Height - d) / 2f, d, d);
            if (selected)
                using (var b = new SolidBrush(Purple)) g.FillEllipse(b, dot);
            else
                using (var p = new Pen(Muted)) g.DrawEllipse(p, dot);
            var r = new Rectangle(Px(34), 0, Width - Px(34), Height);
            TextRenderer.DrawText(g, Text, selected ? Bold : Body, r, Ink, TextFormatFlags.VerticalCenter | TextFormatFlags.Left | TextFormatFlags.NoPrefix);
            if (Focused && ShowFocusCues)
                using (var p = new Pen(Gold, Px(2)))
                using (var path = Round(new RectangleF(1, 1, Width - 3, Height - 3), Px(10))) g.DrawPath(p, path);
        }
    }
}
