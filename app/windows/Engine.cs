using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using System.Web.Script.Serialization;

namespace GPUEnsembleApp
{
    /// <summary>Where the engine is: the zip's python\python.exe and app\ folder next to this exe.</summary>
    static class Engine
    {
        public static string BaseDir => AppDomain.CurrentDomain.BaseDirectory;

        /// <summary>python.exe of the zip; for a development build, GPUENSEMBLE_PYTHON or python on PATH.</summary>
        public static string Python
        {
            get
            {
                var env = Environment.GetEnvironmentVariable("GPUENSEMBLE_PYTHON");
                if (!string.IsNullOrEmpty(env)) return env!;
                var zip = Path.Combine(BaseDir, "python", "python.exe");
                return File.Exists(zip) ? zip : "python";
            }
        }

        public static string Home
        {
            get
            {
                var env = Environment.GetEnvironmentVariable("GPUENSEMBLE_HOME");
                return string.IsNullOrEmpty(env) ? Path.Combine(BaseDir, "data") : env!;
            }
        }

        public static ProcessStartInfo StartInfo(IEnumerable<string> args)
        {
            var psi = new ProcessStartInfo(Python, "-m gpuensemble_planner " + Quote(args))
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
                WorkingDirectory = BaseDir,
            };
            psi.EnvironmentVariables["GPUENSEMBLE_HOME"] = Home;
            psi.EnvironmentVariables["GPUENSEMBLE_PROG"] = "gpuensemble.cmd";
            var models = Settings.ModelsDir;
            if (models != null) psi.EnvironmentVariables["GPUENSEMBLE_MODELS"] = models;
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            psi.EnvironmentVariables["PYTHONUNBUFFERED"] = "1";
            return psi;
        }

        static string Quote(IEnumerable<string> args)
        {
            var sb = new StringBuilder();
            foreach (var a in args)
            {
                if (sb.Length > 0) sb.Append(' ');
                if (a.Length > 0 && a.IndexOfAny(new[] { ' ', '\t', '"' }) < 0) { sb.Append(a); continue; }
                sb.Append('"').Append(a.Replace("\"", "\\\"")).Append('"');
            }
            return sb.ToString();
        }

        /// <summary>
        /// Runs <c>catalog --update</c>: the newest checked list of models from the repository, new models
        /// found on Hugging Face, and the start of each one's file (a few MB), so the next <c>state</c> lists them.
        /// Returns what it said.
        /// </summary>
        /// <param name="progress">Called with (files read, files to read) as the engine says "read N/M".</param>
        public static Task<string> UpdateCatalog(Action<int, int>? progress = null)
        {
            return Task.Run(() =>
            {
                if (StateFile != null) return "";
                var p = new ChildProcess(StartInfo(new List<string> { "catalog", "--update" }));
                var output = new StringBuilder();
                p.Output += line =>
                {
                    var m = System.Text.RegularExpressions.Regex.Match(line ?? "", @"^read (\d+)/(\d+)\s*$");
                    if (m.Success) { progress?.Invoke(int.Parse(m.Groups[1].Value), int.Parse(m.Groups[2].Value)); return; }
                    lock (output) output.AppendLine(line);
                };
                p.Error += line => { lock (output) output.AppendLine(line); };
                p.Start();
                p.StandardInput.Close();
                // Each file read is kept, so a run that is stopped here goes on from there the next time.
                p.WaitForExit(1_800_000);
                if (!p.HasExited) { p.Stop(); output.AppendLine("timeout"); }
                lock (output) return output.ToString();
            });
        }

        /// <summary>
        /// Runs <c>catalog --add SOURCE</c> (a model from Hugging Face on this PC's own list) or
        /// <c>catalog --remove ID</c>. Returns whether it worked and what it said.
        /// </summary>
        public static Task<(bool Ok, string Output)> Catalog(params string[] args) => Short("catalog", args);

        /// <summary><c>models --delete ID</c>: a downloaded model's files leave the models folder. Whether it worked and what it said.</summary>
        public static Task<(bool Ok, string Output)> DeleteModel(string id) => Short("models", "--delete", id);

        /// <summary>A short engine command (seconds, a few minutes at most); whether it worked and what it said.</summary>
        static Task<(bool Ok, string Output)> Short(string command, params string[] args)
        {
            return Task.Run(() =>
            {
                if (StateFile != null) return (false, "");
                var list = new List<string> { command };
                list.AddRange(args);
                var p = new ChildProcess(StartInfo(list));
                var output = new StringBuilder();
                p.Output += line => { lock (output) output.AppendLine(line); };
                p.Error += line => { lock (output) output.AppendLine(line); };
                p.Start();
                p.StandardInput.Close();
                // It reads the repository's file list and the start of one file: seconds, a few minutes at most.
                if (!p.WaitForExit(600_000)) { p.Stop(); lock (output) output.AppendLine("timeout"); }
                var ok = p.ExitCode == 0;
                lock (output) return (ok, output.ToString());
            });
        }

        /// <summary>
        /// Checks the team chosen by hand again on the cards the last <c>state</c> found (<c>team-check</c>), after a change
        /// of a role or a model: about a second on the E5, where a whole <c>state</c> takes 30-37 s (2026-12-04: it plans
        /// every model of the list for Home and looks for the other PCs). The team, or null (then read the whole state).
        /// </summary>
        public static Task<(Dictionary<string, object>? Team, string Log)> CheckTeam(bool askOtherPcs)
        {
            return Task.Run<(Dictionary<string, object>?, string)>(() =>
            {
                if (StateFile != null) return (null, "");
                var args = new List<string> { "team-check", "--team", TeamChoice.TeamPath };
                if (askOtherPcs) { args.Add("--remote"); args.Add("auto"); }
                args.AddRange(Settings.SkipArgs());
                var p = new ChildProcess(StartInfo(args));
                var output = new StringBuilder();
                var errors = new StringBuilder();
                p.Output += line => { lock (output) output.AppendLine(line); };
                p.Error += line => { lock (errors) errors.AppendLine(line); };
                p.Start();
                p.StandardInput.Close();
                p.WaitForExit(120_000);
                if (!p.HasExited) { p.Stop(); return (null, "team-check: timeout\n" + errors); }
                if (p.ExitCode != 0) return (null, errors.ToString());
                try
                {
                    var json = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };
                    if (json.DeserializeObject(output.ToString()) is Dictionary<string, object> d && d.TryGetValue("team", out var t) &&
                        t is Dictionary<string, object> team)
                        return (team, errors.ToString());
                    return (null, "team-check: no team\n" + errors);
                }
                catch (Exception e) { return (null, e.Message + "\n" + errors); }
            });
        }

        /// <summary>Runs <c>state</c> (see the planner's appstate.py) and parses its JSON.</summary>
        /// <summary>
        /// With <c>--state FILE</c> the app shows that saved <c>state</c> output instead of asking the engine:
        /// for checking how a page looks with many PCs or GPUs that are not there.
        /// </summary>
        public static string? StateFile { get; set; }

        /// <param name="onLine">Each line the engine writes on stderr, as it comes (finding the other PCs, notes): the
        /// Log page shows them while the reading runs, which took minutes on some PCs with nothing to show for it.</param>
        public static Task<StateResult> ReadState(bool askOtherPcs, Action<string>? onLine = null)
        {
            return Task.Run(() =>
            {
                if (StateFile != null)
                {
                    try
                    {
                        var json = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };
                        var d = json.DeserializeObject(System.IO.File.ReadAllText(StateFile, Encoding.UTF8)) as Dictionary<string, object>;
                        return new StateResult(d == null ? null : new State(d), "read " + StateFile + "\n");
                    }
                    catch (Exception e) { return new StateResult(null, e.Message); }
                }
                var args = new List<string> { "state" };
                if (askOtherPcs) { args.Add("--remote"); args.Add("auto"); }
                args.AddRange(Settings.SkipArgs());
                if (Settings.Fortissimo) args.Add("--fortissimo");  // the model that mode would start by itself
                if (Settings.HandTeam) { args.Add("--team"); args.Add(TeamChoice.TeamPath); }  // the team chosen card by card
                else
                {
                    if (Settings.Video) { args.Add("--video"); args.Add("auto"); }  // the team a concerto start runs
                    if (Settings.Image) { args.Add("--image"); args.Add("auto"); }
                }
                var p = new ChildProcess(StartInfo(args));
                var output = new StringBuilder();
                var errors = new StringBuilder();
                p.Output += line => { lock (output) output.AppendLine(line); };
                p.Error += line => { lock (errors) errors.AppendLine(line); onLine?.Invoke(line); };
                p.Start();
                p.StandardInput.Close();
                // Planning every model of the list for this PC's cards and other PCs' takes a while on an old
                // CPU: tens of seconds with four cards on the E5 (dual Xeon E5-2680 v1). Before the planner
                // shared stage prices across card orders it took 270 s there, and this limit, then 120 s,
                // left the app with nothing to show.
                p.WaitForExit(300_000);
                if (!p.HasExited) { p.Stop(); return new StateResult(null, "timeout\n" + errors); }
                try
                {
                    var json = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };
                    var d = json.DeserializeObject(output.ToString()) as Dictionary<string, object>;
                    return new StateResult(d == null ? null : new State(d), errors.ToString());
                }
                catch (Exception e) { return new StateResult(null, e.Message + "\n" + errors); }
            });
        }
    }

    /// <summary>What the user chose in the window, kept in data\app-settings.json.</summary>
    static class Settings
    {
        static string FilePath => Path.Combine(Engine.Home, "app-settings.json");

        static Dictionary<string, object> Read()
        {
            try
            {
                if (File.Exists(FilePath) &&
                    new JavaScriptSerializer().DeserializeObject(File.ReadAllText(FilePath, Encoding.UTF8)) is Dictionary<string, object> d)
                    return d;
            }
            catch (Exception) { }
            return new Dictionary<string, object>();
        }

        // The other PCs' addresses the user typed on the Other PCs page: the engine asks them too when it looks
        // for workers (cli.saved_addresses reads the same file, <home>/pcs.json).
        static string PcsPath => Path.Combine(Engine.Home, "pcs.json");

        public static List<string> PcAddresses()
        {
            try
            {
                if (File.Exists(PcsPath) &&
                    new JavaScriptSerializer().DeserializeObject(File.ReadAllText(PcsPath, Encoding.UTF8)) is Dictionary<string, object> d &&
                    d.TryGetValue("addresses", out var v) && v is object[] items)
                    return items.OfType<string>().Select(a => a.Trim()).Where(a => a.Length > 0).Distinct().ToList();
            }
            catch (Exception) { }
            return new List<string>();
        }

        static void WritePcAddresses(List<string> addresses)
        {
            Directory.CreateDirectory(Engine.Home);
            File.WriteAllText(PcsPath, new JavaScriptSerializer().Serialize(new Dictionary<string, object> { ["addresses"] = addresses }), new UTF8Encoding(false));
        }

        public static void AddPcAddress(string address)
        {
            var list = PcAddresses();
            if (!list.Contains(address, StringComparer.OrdinalIgnoreCase)) list.Add(address);
            WritePcAddresses(list);
        }

        public static void RemovePcAddress(string address)
        {
            try { WritePcAddresses(PcAddresses().Where(a => !string.Equals(a, address, StringComparison.OrdinalIgnoreCase)).ToList()); }
            catch (Exception) { }
        }

        /// <summary>The folder models are downloaded to and looked for in; null for the default (data\models).</summary>
        public static string? ModelsDir
        {
            get => Get("models_dir");
            set => Put("models_dir", value);
        }

        /// <summary>The window's language, "ja" or "en"; null to follow the language of Windows.</summary>
        public static string? Language
        {
            get => Get("language") is string s && (s == "ja" || s == "en") ? s : null;
            set => Put("language", value);
        }

        /// <summary>
        /// What this PC does: "auto" lends its GPUs while no model runs here and stops lending to run one; "main" never
        /// lends; "lend" only lends; null until the user chooses (the app asks on its first start and lends nothing before).
        /// </summary>
        public static string? Role
        {
            get => Get("role") is string s && (s == "auto" || s == "main" || s == "lend") ? s : null;
            set => Put("role", value);
        }

        /// <summary>
        /// How the start button runs models: false = ensemble (one model split over the cards, the default), true =
        /// conductor mode (a model of its own on each card, directed by a main model on the largest card; <c>up --mode conductor</c>).
        /// </summary>
        public static bool Conductor
        {
            get => ConcertoOffered && Get("mode") == "conductor";
            set => Put("mode", value ? "conductor" : null);
        }

        /// <summary>
        /// Fortissimo mode (<c>up --mode fortissimo</c>): the largest model that this PC holds together with the PCs it
        /// links, with the RAM they lend and with experts read from this PC's drive. Slow, and experimental.
        /// </summary>
        public static bool Fortissimo
        {
            get => FortissimoOffered && Get("mode") == "fortissimo";
            set => Put("mode", value ? "fortissimo" : null);
        }

        static bool? fortissimoOffered;

        /// <summary>
        /// Whether this version offers Fortissimo mode (<c>state</c>'s <c>fortissimo</c>). Until the first state of this
        /// run is read (30 s and more on a slow PC), what the last run read: the lending starts before that, and
        /// with "lend RAM too" on it has to lend the RAM from its first start.
        /// </summary>
        public static bool FortissimoOffered
        {
            get => fortissimoOffered ?? Get("fortissimo_offered") == "on";
            set
            {
                if (fortissimoOffered == value) return;
                fortissimoOffered = value;
                try { if ((Get("fortissimo_offered") == "on") != value) Put("fortissimo_offered", value ? "on" : null); }
                catch (IOException) { }
                catch (UnauthorizedAccessException) { }
            }
        }

        /// <summary>
        /// While this PC lends its GPUs, whether it lends its RAM too (<c>worker --lend-ram</c>), for a main PC in
        /// Fortissimo mode. Off unless the user turns it on.
        /// </summary>
        public static bool LendRam
        {
            get => FortissimoOffered && Get("lend_ram") == "on";
            set => Put("lend_ram", value ? "on" : null);
        }

        /// <summary>
        /// Whether this version offers conductor mode (<c>state</c>'s <c>concerto</c>; false in the public release and
        /// until the first state is read). Without it the mode switch is hidden and every start is an ensemble.
        /// </summary>
        public static bool ConcertoOffered { get; set; }

        /// <summary>Whether main PCs on this PC's private home network are let in without asking (on unless turned off).</summary>
        public static bool TrustLan
        {
            get => Get("trust_lan") != "off";
            set => Put("trust_lan", value ? null : "off");
        }

        /// <summary>The window's colors ("charcoal" or "light"); null for the default (charcoal).</summary>
        public static string? Theme
        {
            get => Get("theme");
            set => Put("theme", value);
        }

        /// <summary>
        /// Boost mode: <c>up --boost</c> locks the clocks of this PC's cards that run the model until it stops. It asks for
        /// administrator rights each time and draws more power, so it is off unless the user turns it on.
        /// </summary>
        /// <summary>
        /// Concerto mode with a video member on a card of its own (<c>up --mode conductor --video auto</c>): MiniMax H3 where
        /// the card runs it (RTX 20-50 on Windows), else Wan 2.2 5B. Off unless the user turns it on: it takes a card from the
        /// language models, and MiniMax H3 is a large download the first time.
        /// </summary>
        public static bool Video
        {
            get => Get("video") == "auto";
            set => Put("video", value ? "auto" : null);
        }

        /// <summary>The video lengths the app offers (seconds); the first is the default.</summary>
        public static readonly int[] VideoLengths = { 5, 10, 15 };

        /// <summary>
        /// The longest clip the video member makes when a user asks for a length (<c>up --video-seconds N</c>): 10 or 15 s;
        /// null for the model's own (MiniMax H3 5 s). Longer clips take longer to make (about in proportion), and MiniMax
        /// H3's sound was found worse at 14 s by the recipe's author, so 5 s stays the default.
        /// </summary>
        public static int? VideoSeconds
        {
            get => int.TryParse(Get("video_seconds"), out var n) && n > VideoLengths[0] && n <= 60 ? n : (int?)null;
            set => Put("video_seconds", value == null || value <= VideoLengths[0] ? null : value.ToString());
        }

        /// <summary>
        /// Concerto mode with a picture member on a card of its own (<c>up --mode conductor --image auto</c>): Z-Image Turbo on
        /// this PC's smallest card (another PC's when this PC has none free). Off unless the user turns it on.
        /// </summary>
        public static bool Image
        {
            get => Get("image") == "auto";
            set => Put("image", value ? "auto" : null);
        }

        /// <summary>
        /// The model Home's Start runs (<c>"home_model"</c>, a catalog id): the one last started from the Models page, so that
        /// a user who prefers another model does not have to choose it again each time; null for the recommended one.
        /// </summary>
        public static string? HomeModel
        {
            get => Get("home_model");
            set => Put("home_model", value);
        }

        /// <summary>Models tagged "uncensored" are listed on the Models page (off: they are hidden).</summary>
        public static bool ShowUncensored
        {
            get => Get("show_uncensored") == "on";
            set => Put("show_uncensored", value ? "on" : null);
        }

        public static bool Boost
        {
            get => Get("boost") == "on";
            set => Put("boost", value ? "on" : null);
        }

        /// <summary>Start a model that reads pictures with its picture reader (<c>up --see</c>); off by default.</summary>
        public static bool See
        {
            get => Get("see") == "on";
            set => Put("see", value ? "on" : null);
        }

        /// <summary>
        /// The context length the model runs with (<c>up --ctx N</c>), in tokens; null for automatic (the longest this PC holds
        /// at about the speed of 8192). A longer one lets more text in, and may move layers to the CPU, which is slower.
        /// </summary>
        public static int? Context
        {
            get => int.TryParse(Get("context"), out var n) && n > 0 ? n : (int?)null;
            set => Put("context", value?.ToString());
        }

        /// <summary>
        /// GPUEnsemble's own engine (beta) runs the models it can (<c>up --engine auto</c>; llama.cpp runs the others and
        /// takes over when the engine does not start): on unless the user turns it off ("engine": "llama.cpp").
        /// </summary>
        public static bool OwnEngine
        {
            get => Get("engine") != "llama.cpp";
            set => Put("engine", value ? null : "llama.cpp");
        }

        /// <summary>
        /// Whether the user picks the GPUs that run models (on: the cards in <see cref="SkippedGpus"/> are left out with
        /// <c>--skip-gpu</c>); off, the default, uses every card found, this PC's and those other PCs lend.
        /// </summary>
        public static bool ManualGpus
        {
            get => Get("gpu_choice") == "manual";
            set => Put("gpu_choice", value ? "manual" : null);
        }

        /// <summary>The cards the user unticked (their names in <c>state</c>'s <c>gpus</c>), kept while the choice is automatic
        /// too, so that the manual choice comes back as it was.</summary>
        public static List<string> SkippedGpus
        {
            get => (Get("skip_gpus") ?? "").Split(new[] { '\n' }, StringSplitOptions.RemoveEmptyEntries).ToList();
            set => Put("skip_gpus", string.Join("\n", value.Distinct()));
        }

        /// <summary>
        /// Concerto mode: whether the user gives each card its role and model (on, with the GPUs chosen by hand: the team in
        /// <see cref="TeamChoice"/>); off, the default, the team is picked from the cards and the list of models.
        /// </summary>
        public static bool ManualTeam
        {
            get => Get("team_choice") == "manual";
            set => Put("team_choice", value ? "manual" : null);
        }

        /// <summary>The next concerto start and <c>state</c> take the team chosen by hand (<c>--team</c>).</summary>
        public static bool HandTeam => Conductor && ManualGpus && ManualTeam && File.Exists(TeamChoice.TeamPath);

        /// <summary><c>--skip-gpu NAME</c> for each card left out, for <c>state</c> and <c>up</c>; none unless the choice is manual.</summary>
        public static IEnumerable<string> SkipArgs()
        {
            if (!ManualGpus) yield break;
            foreach (var name in SkippedGpus) { yield return "--skip-gpu"; yield return name; }
        }

        const string RunKey = @"Software\Microsoft\Windows\CurrentVersion\Run";
        const string RunName = "GPUEnsemble";

        /// <summary>
        /// Whether Windows opens this app (in the notification area) when the user signs in: a value under the user's
        /// own Run key, which needs no administrator and goes with "off".
        /// </summary>
        public static bool OpenAtSignIn
        {
            get
            {
                try
                {
                    using (var key = Microsoft.Win32.Registry.CurrentUser.OpenSubKey(RunKey))
                        return key?.GetValue(RunName) is string v && v.IndexOf(System.Windows.Forms.Application.ExecutablePath, StringComparison.OrdinalIgnoreCase) >= 0;
                }
                catch (Exception) { return false; }
            }
            set
            {
                using (var key = Microsoft.Win32.Registry.CurrentUser.CreateSubKey(RunKey))
                {
                    if (value) key.SetValue(RunName, "\"" + System.Windows.Forms.Application.ExecutablePath + "\" --tray");
                    else if (key.GetValue(RunName) != null) key.DeleteValue(RunName);
                }
            }
        }

        static string? Get(string key) => Read().TryGetValue(key, out var v) && v is string s && s.Length > 0 ? s : null;

        static void Put(string key, string? value)
        {
            var d = Read();
            if (string.IsNullOrEmpty(value)) d.Remove(key); else d[key] = value!;
            Directory.CreateDirectory(Engine.Home);
            File.WriteAllText(FilePath, new JavaScriptSerializer().Serialize(d), new UTF8Encoding(false));
        }
    }

    sealed class StateResult
    {
        /// <summary>The state with its team checked again (<c>team-check</c>), when only the team was read.</summary>
        public static StateResult WithTeam(State state, Dictionary<string, object> team, string log) => new StateResult(state.WithTeam(team), log);

        public StateResult(State? state, string log) { State = state; Log = log; }
        public State? State { get; }
        public string Log { get; }
    }

    /// <summary>The planner's <c>state</c> JSON with typed getters.</summary>
    sealed class State
    {
        readonly Dictionary<string, object> d;
        public State(Dictionary<string, object> d) { this.d = d; }

        /// <summary>This state with another <c>team</c> (what <c>team-check</c> says of the team chosen by hand).</summary>
        public State WithTeam(Dictionary<string, object> team) => new State(new Dictionary<string, object>(d) { ["team"] = team });

        public string? Best => d.TryGetValue("best", out var v) ? v as string : null;
        public bool LlamaCpp => d.TryGetValue("llama_cpp", out var v) && v is bool b && b;
        /// <summary>This version offers conductor mode (<c>concerto</c>; a state without the key does not).</summary>
        public bool Concerto => d.TryGetValue("concerto", out var v) && v is bool b && b;
        /// <summary>This version offers Fortissimo mode (<c>fortissimo</c>; a state without the key does not).</summary>
        public bool Fortissimo => d.TryGetValue("fortissimo", out var f) && f is bool fb && fb;
        /// <summary>The model Fortissimo mode would start by itself (<c>fortissimo_pick</c>, with <c>state --fortissimo</c>), or null.</summary>
        public Dictionary<string, object>? FortissimoPick => d.TryGetValue("fortissimo_pick", out var v) ? v as Dictionary<string, object> : null;
        public string ModelsDir => Str(d, "models_dir");
        /// <summary>This PC's GPUEnsemble version, as the engine says it ("" from an engine before 0.1.6).</summary>
        public string AppVersion => Str(d, "app_version");
        /// <summary>A newer GPUEnsemble that has been released (<c>{"version", "url"}</c>, updates.notice), else null.</summary>
        public Dictionary<string, object>? Latest => d.TryGetValue("latest", out var v) ? v as Dictionary<string, object> : null;
        public IEnumerable<Dictionary<string, object>> Gpus => List("gpus");
        public IEnumerable<Dictionary<string, object>> Workers => List("workers");
        public IEnumerable<Dictionary<string, object>> Models => List("models");
        public IEnumerable<string> Notes { get { foreach (var o in Arr("notes")) if (o is string s) yield return s; } }

        /// <summary>The team conductor mode would run here (<c>state</c>'s <c>team</c>): conductor first, then the agents.</summary>
        public IEnumerable<Dictionary<string, object>> TeamMembers
        {
            get
            {
                if (d.TryGetValue("team", out var t) && t is Dictionary<string, object> team && team.TryGetValue("members", out var v) && v is object[] a)
                    foreach (var o in a) if (o is Dictionary<string, object> x) yield return x;
            }
        }

        /// <summary>Better-ranked models than the downloaded ones the team uses (<c>team.better</c>): what to propose.</summary>
        public IEnumerable<Dictionary<string, object>> TeamBetter
        {
            get
            {
                if (d.TryGetValue("team", out var t) && t is Dictionary<string, object> team && team.TryGetValue("better", out var v) && v is object[] a)
                    foreach (var o in a) if (o is Dictionary<string, object> x) yield return x;
            }
        }

        /// <summary>The team is the one chosen by hand (<c>state --team</c>): its members carry <c>problems</c> and <c>warnings</c>.</summary>
        public bool TeamManual => Team != null && Flag(Team, "manual");
        /// <summary>The team chosen by hand can start (no member has a problem, and the file reads).</summary>
        public bool TeamOk => Team != null && Flag(Team, "ok");
        /// <summary>Why the team chosen by hand does not read: no_conductor, no_agent, same_card, bad_file; else "".</summary>
        public string TeamErrorCode => Team != null ? Str(Team, "error_code") : "";

        /// <summary>What a card (or cards joined, or another PC) can take, by its <c>gpu</c> in the team file: <c>llm</c>, <c>image</c>,
        /// <c>video</c> lists (<c>state --team</c>'s <c>team.choices</c>); null when the engine did not say.</summary>
        public Dictionary<string, object>? TeamChoices(string gpu) =>
            Team != null && Team.TryGetValue("choices", out var v) && v is Dictionary<string, object> all && all.TryGetValue(gpu, out var c)
                ? c as Dictionary<string, object> : null;

        Dictionary<string, object>? Team => d.TryGetValue("team", out var t) ? t as Dictionary<string, object> : null;

        /// <summary>Why there is no team (too few cards, nothing fits), else "".</summary>
        public string TeamError => d.TryGetValue("team", out var t) && t is Dictionary<string, object> team ? Str(team, "error") : "";

        public Dictionary<string, object>? Model(string id)
        {
            foreach (var m in Models) if (Str(m, "id") == id) return m;
            return null;
        }

        object[] Arr(string key) => d.TryGetValue(key, out var v) && v is object[] a ? a : new object[0];

        IEnumerable<Dictionary<string, object>> List(string key)
        {
            foreach (var o in Arr(key)) if (o is Dictionary<string, object> x) yield return x;
        }

        public static string Str(Dictionary<string, object> x, string key) =>
            x.TryGetValue(key, out var v) && v != null ? Convert.ToString(v, System.Globalization.CultureInfo.InvariantCulture) ?? "" : "";

        public static double Num(Dictionary<string, object> x, string key) =>
            x.TryGetValue(key, out var v) && v != null ? Convert.ToDouble(v, System.Globalization.CultureInfo.InvariantCulture) : 0.0;

        public static bool Flag(Dictionary<string, object> x, string key) => x.TryGetValue(key, out var v) && v is bool b && b;

        /// <summary>A model's tags ("uncensored"), lower case; none from an older engine.</summary>
        public static List<string> Tags(Dictionary<string, object> x)
        {
            var tags = new List<string>();
            if (x.TryGetValue("tags", out var v) && v is object[] a)
                foreach (var t in a) if (t is string s && s.Length > 0) tags.Add(s.ToLowerInvariant());
            return tags;
        }
    }

    /// <summary>
    /// A child process of the engine whose output arrives line by line. It goes into a job object that
    /// ends it when this app ends for any reason (the engine puts llama-server into a job of its own,
    /// which ends with it), and <see cref="Stop"/> ends it at once.
    /// </summary>
    sealed class ChildProcess
    {
        readonly Process proc;
        public event Action<string>? Output;
        public event Action<string>? Error;
        public event Action<int>? Exited;

        public ChildProcess(ProcessStartInfo psi)
        {
            proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
            proc.OutputDataReceived += (_, e) => { if (e.Data != null) Output?.Invoke(e.Data); };
            proc.ErrorDataReceived += (_, e) => { if (e.Data != null) Error?.Invoke(e.Data); };
            proc.Exited += (_, __) =>
            {
                proc.WaitForExit(); // lets the last output lines through first
                Exited?.Invoke(proc.ExitCode);
            };
        }

        public StreamWriter StandardInput => proc.StandardInput;
        public bool HasExited { get { try { return proc.HasExited; } catch (InvalidOperationException) { return true; } } }

        public void Start()
        {
            proc.Start();
            Job.Add(proc);
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();
        }

        public bool WaitForExit(int ms) => proc.WaitForExit(ms);

        /// <summary>The exit code, once the last output line has been passed on (-1 while it runs).</summary>
        public int ExitCode
        {
            get
            {
                try { if (!proc.HasExited) return -1; proc.WaitForExit(); return proc.ExitCode; }
                catch (InvalidOperationException) { return -1; }
            }
        }

        public void Send(string line)
        {
            try { proc.StandardInput.WriteLine(line); proc.StandardInput.Flush(); }
            catch (IOException) { }
            catch (InvalidOperationException) { }
        }

        public void Stop()
        {
            try { if (!proc.HasExited) proc.Kill(); } catch (InvalidOperationException) { } catch (System.ComponentModel.Win32Exception) { }
        }
    }

    /// <summary>One job object for every child: closing its last handle (this app ending) ends them all.</summary>
    static class Job
    {
        static IntPtr handle = IntPtr.Zero;
        static readonly object gate = new object();

        public static void Add(Process p)
        {
            lock (gate)
            {
                if (handle == IntPtr.Zero) handle = Create();
                if (handle != IntPtr.Zero) AssignProcessToJobObject(handle, p.Handle);
            }
        }

        static IntPtr Create()
        {
            var job = CreateJobObject(IntPtr.Zero, null);
            if (job == IntPtr.Zero) return job;
            var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
            info.BasicLimitInformation.LimitFlags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            int size = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
            var ptr = Marshal.AllocHGlobal(size);
            try
            {
                Marshal.StructureToPtr(info, ptr, false);
                SetInformationJobObject(job, 9 /* JobObjectExtendedLimitInformation */, ptr, (uint)size);
            }
            finally { Marshal.FreeHGlobal(ptr); }
            return job;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
        static extern IntPtr CreateJobObject(IntPtr attributes, string? name);

        [DllImport("kernel32.dll")]
        static extern bool SetInformationJobObject(IntPtr job, int infoClass, IntPtr info, uint length);

        [DllImport("kernel32.dll")]
        static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

        [StructLayout(LayoutKind.Sequential)]
        struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct IO_COUNTERS
        {
            public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount;
            public ulong ReadTransferCount, WriteTransferCount, OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }
    }

    /// <summary>What the engine's console lines say, for the parts the app shows.</summary>
    static class Lines
    {
        // hub._progress: "  name: 12.34 / 59.03 GiB   85.2 MB/s  about 9 min left"
        static readonly Regex progress = new Regex(@"(?<done>\d+(?:\.\d+)?) / (?<total>\d+(?:\.\d+)?) GiB\s+(?<rate>\d+(?:\.\d+)?) MB/s\s+about (?<min>\d+) min left");
        // llamacpp.run: "ready: http://127.0.0.1:8080/v1 (...)"
        static readonly Regex ready = new Regex(@"^ready: (?<url>https?://\S+?)/v1\b");
        // discovery.Approvals.request: "PC 'name' at 1.2.3.4 asks to use these GPUs. ..."
        static readonly Regex asks = new Regex(@"^PC '(?<name>.*)' at (?<address>[0-9a-fA-F:.]+) asks to use these GPUs");
        // worker.start: "PC 'name' at 1.2.3.4 is on this PC's home network ..." / "... is signed in to Tailscale ..."
        static readonly Regex linked = new Regex(@"^PC '(?<name>.*)' at (?<address>[0-9a-fA-F:.]+) is (?<how>on this PC's home network|signed in to Tailscale)");
        // gate.Gate with announce: "gate: the PC at 1.2.3.4 is using these GPUs" / "... is done with these GPUs"
        static readonly Regex using_ = new Regex(@"^gate: the PC at (?<address>[0-9a-fA-F:.]+) is (?<what>using|done with) these GPUs");
        // serving: "the PC at 1.2.3.4 asks this PC to run ID itself" / "stopped ID for the PC at ..." / "could not run ID for the PC at ..."
        static readonly Regex serving = new Regex(@"^(?:the PC at (?<start>[0-9a-fA-F:.]+) asks this PC to run |(?:stopped|could not run) \S+ for the PC at (?<end>[0-9a-fA-F:.]+))");
        // cli._up: "starting llama-server with NAME; ..." (gpue-server when GPUEnsemble's own engine runs the model)
        static readonly Regex starting = new Regex(@"^starting (?:llama|gpue)-server with (?<name>[^;]+);");

        public static bool Progress(string line, out double done, out double total, out int minutes)
        {
            var m = progress.Match(line);
            done = total = 0; minutes = 0;
            if (!m.Success) return false;
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            done = double.Parse(m.Groups["done"].Value, inv);
            total = double.Parse(m.Groups["total"].Value, inv);
            minutes = int.Parse(m.Groups["min"].Value, inv);
            return true;
        }

        public static string? Ready(string line) { var m = ready.Match(line); return m.Success ? m.Groups["url"].Value + "/" : null; }

        public static bool Asks(string line, out string name, out string address)
        {
            var m = asks.Match(line);
            name = m.Success ? m.Groups["name"].Value : "";
            address = m.Success ? m.Groups["address"].Value : "";
            return m.Success;
        }

        /// <summary>A main PC let in without asking: on the home LAN (<paramref name="lan"/>) or the same Tailscale account.</summary>
        public static bool Linked(string line, out string name, out string address, out bool lan)
        {
            var m = linked.Match(line);
            name = m.Success ? m.Groups["name"].Value : "";
            address = m.Success ? m.Groups["address"].Value : "";
            lan = m.Success && m.Groups["how"].Value.StartsWith("on", StringComparison.Ordinal);
            return m.Success;
        }

        /// <summary>A PC starts (true) or stops (false) using the lent GPUs, through the RPC gate or by running a model here.</summary>
        public static bool Using(string line, out string address, out bool starts, out bool runsModel)
        {
            var m = using_.Match(line);
            runsModel = false;
            if (m.Success)
            {
                address = m.Groups["address"].Value;
                starts = m.Groups["what"].Value == "using";
                return true;
            }
            m = serving.Match(line);
            runsModel = m.Success;
            starts = m.Success && m.Groups["start"].Success;
            address = !m.Success ? "" : starts ? m.Groups["start"].Value : m.Groups["end"].Value;
            return m.Success;
        }

        /// <summary>The worker's notes on what keeps other PCs from reaching it (Windows' network profile, its firewall).</summary>
        public static string? Unreachable(string line) =>
            line.StartsWith("note: ", StringComparison.Ordinal) && line.IndexOf("cannot reach this worker", StringComparison.Ordinal) >= 0
                ? line.Substring(6) : null;

        public static string? Starting(string line) { var m = starting.Match(line); return m.Success ? m.Groups["name"].Value : null; }

        /// <summary>
        /// What a start is doing, from the engine's and llama-server's lines (a concerto member's lines carry its name in
        /// front): "start", "remote" (weights go to or are fetched by another PC), "load" (weights into the cards and RAM),
        /// "context" (the KV cache), "warmup"; null for any other line. A viewer waited 220 s to start and 163 s to warm
        /// up (2026-12) with nothing on Home but "the first start can take a few minutes".
        /// </summary>
        public static string? Phase(string line)
        {
            if (starting.IsMatch(line)) return "start";
            // GPUEnsemble's own engine reads the weights as soon as it starts and writes nothing until it listens
            // (Home showed "Starting the model" for all 73 s of a Qwen4 load on the E5, 2026-12-14)
            if (line.StartsWith("starting: ", StringComparison.Ordinal) && line.IndexOf("gpue-server", StringComparison.Ordinal) >= 0) return "load";
            if (line.StartsWith("remote: the PC at ", StringComparison.Ordinal)) return "remote";
            if (line.StartsWith("loaded in ", StringComparison.Ordinal) && line.IndexOf("warming up", StringComparison.Ordinal) >= 0) return "warmup";
            if (line.IndexOf("llama_context:", StringComparison.Ordinal) >= 0 || line.IndexOf("llama_kv_cache", StringComparison.Ordinal) >= 0) return "context";
            if (line.IndexOf("load_model: initializing", StringComparison.Ordinal) >= 0) return "context";
            // (the bundled llama-server writes only "load_model: loading model" while the weights load: the E5, 2026-12-14)
            if (line.IndexOf("load_tensors:", StringComparison.Ordinal) >= 0 || line.IndexOf("llama_model_loader:", StringComparison.Ordinal) >= 0
                || line.IndexOf("load_model: loading model", StringComparison.Ordinal) >= 0) return "load";
            return null;
        }

        /// <summary>
        /// Why a model stopped, from the last lines of its log, for people who do not read llama.cpp's English:
        /// "vram" (a card ran out of memory), "ram", "port", "file" (the model file cannot be read), "remote" (another PC's
        /// GPUs cannot be reached), "disk" (a download filled the drive), "network" (Hugging Face cannot be reached), else null. The app showed only "Stopped with an error" and llama-server's exit code.
        /// </summary>
        public static string? FailureCause(IList<string> log)
        {
            for (int i = log.Count - 1, seen = 0; i >= 0 && seen < 300; i--, seen++)
            {
                var l = log[i].ToLowerInvariant();
                if (l.Contains("out of memory") || l.Contains("erroroutofdevicememory") || l.Contains("cudamalloc failed")
                    || (l.Contains("failed to allocate") && (l.Contains("cuda") || l.Contains("vulkan") || l.Contains("buffer"))))
                    return "vram";
                if (l.Contains("bad_alloc") || l.Contains("not enough memory") || l.Contains("paging file is too small")) return "ram";
                if (l.Contains("couldn't bind") || l.Contains("failed to bind") || l.Contains("address already in use")) return "port";
                if (l.Contains("error loading model") || l.Contains("failed to load model") || l.Contains("invalid magic")
                    || l.Contains("tensor data is not within the file bounds"))
                    return "file";
                if (l.Contains("failed to connect to") || l.Contains("no rpc server answers")) return "remote";
                // a download (hub.pull): the drive is full, or Hugging Face cannot be reached
                if (l.Contains("gib more but") || l.Contains("no space left on device") || l.Contains("not enough space on the disk")
                    || l.Contains("errno 28")) return "disk";
                if (l.StartsWith("error: ", StringComparison.Ordinal) && (l.Contains("urlopen error") || l.Contains("getaddrinfo") || l.Contains("timed out")
                    || l.Contains("name resolution") || l.Contains("connection reset") || l.Contains("connection aborted")
                    || l.Contains("remote end closed") || l.Contains("http error 5") || l.Contains("http error 429")))
                    return "network";
            }
            return null;
        }
        // the started command: "starting: ... llama-server -m ... -c 32768 ..."
        static readonly Regex contextArg = new Regex(@"^starting: .* -c (?<n>\d+)\b");
        /// <summary>The context length in a "starting:" line, else null.</summary>
        public static int? Context(string line) { var m = contextArg.Match(line); return m.Success ? int.Parse(m.Groups["n"].Value) : (int?)null; }
    }
}
