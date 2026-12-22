using System;
using System.Collections.Generic;
using System.Linq;
using System.Web.Script.Serialization;

namespace GPUEnsembleApp
{
    enum RunState { Stopped, Starting, Downloading, Ready, Failed }

    /// <summary>
    /// One long-running engine command (up, pull or worker): its state, its log and its progress.
    /// Events arrive on worker threads; the window marshals them to the UI thread.
    /// </summary>
    abstract class Service
    {
        ChildProcess? child;
        readonly List<string> log = new List<string>();
        public event Action? Changed;
        /// <summary>The last run ended by itself with exit code 0 (not stopped by the user, not failed).</summary>
        public bool Succeeded { get; private set; }
        /// <summary>Only the download progress moved: the window updates its bar and text, nothing else.</summary>
        public event Action? Progressed;
        public event Action<string>? LogLine;

        public RunState State { get; protected set; } = RunState.Stopped;
        public double Done { get; private set; }
        public double Total { get; private set; }
        public int MinutesLeft { get; private set; }
        public string LastError { get; private set; } = "";
        public bool Running => child != null && !child.HasExited;

        public string[] Log { get { lock (log) return log.ToArray(); } }

        protected abstract IEnumerable<string> Args();
        protected virtual void OnLine(string line) { }
        /// <summary>Called as the command starts, before its first line.</summary>
        protected virtual void OnStart() { }

        public void Start()
        {
            if (Running) return;
            Done = Total = 0; MinutesLeft = 0; LastError = ""; Succeeded = false;
            OnStart();
            var p = new ChildProcess(Engine.StartInfo(Args()));
            p.Output += Line;
            p.Error += Line;
            p.Exited += code =>
            {
                if (!ReferenceEquals(child, p)) return;
                Succeeded = code == 0 && State != RunState.Stopped;
                State = code == 0 || State == RunState.Stopped ? RunState.Stopped : RunState.Failed;
                child = null;
                Changed?.Invoke();
            };
            child = p;
            State = RunState.Starting;
            Add("> gpuensemble " + string.Join(" ", Args()));
            try { p.Start(); }
            catch (Exception e)
            {
                child = null;
                State = RunState.Failed;
                LastError = e.Message;
                Add("error: " + e.Message);
            }
            Changed?.Invoke();
        }

        public void Stop()
        {
            var p = child;
            if (p == null) return;
            State = RunState.Stopped;
            p.Stop();
            Changed?.Invoke();
        }

        protected void Send(string line) => child?.Send(line);
        protected void Raise() => Changed?.Invoke();

        void Add(string line)
        {
            lock (log)
            {
                log.Add(line);
                if (log.Count > 5000) log.RemoveRange(0, 1000);
            }
            LogLine?.Invoke(line);
        }

        void Line(string line)
        {
            Add(line);
            if (Lines.Progress(line, out var done, out var total, out var min))
            {
                Done = done; Total = total; MinutesLeft = min;
                if (State == RunState.Starting)
                {
                    State = RunState.Downloading;
                    Changed?.Invoke();
                }
                else
                    Progressed?.Invoke();
            }
            else if (line.StartsWith("error: ", StringComparison.Ordinal))
            {
                LastError = line.Substring(7);
                Changed?.Invoke();
            }
            OnLine(line);
        }
    }

    /// <summary><c>up --yes --remote auto [--model ID]</c>: the model server, with the GPUs other PCs lend.</summary>
    sealed class ServerService : Service
    {
        public string? ModelId { get; set; }
        public string? RunningModel { get; private set; }
        public string ChatUrl { get; private set; } = "http://127.0.0.1:8080/";

        protected override IEnumerable<string> Args()
        {
            yield return "up";
            yield return "--yes";
            yield return "--remote";
            yield return "auto";
            foreach (var a in skipAsked) yield return a;  // the cards the user left out (manual choice of GPUs)
            if (Conductor)
            {
                // the team is picked from the cards and the catalog; boost is for a model split over the cards
                yield return "--mode";
                yield return "conductor";
                // the members GPUEnsemble's own engine takes run on it, on this PC and the others (2026-12-17)
                if (ownEngineAsked) { yield return "--engine"; yield return "auto"; }
                // the longest clip the video member makes (the user's 10 or 15 s; none: the model's own, MiniMax H3 5 s)
                if (videoSecondsAsked != null) { yield return "--video-seconds"; yield return videoSecondsAsked.Value.ToString(); }
                if (teamAsked != null) { yield return "--team"; yield return teamAsked; yield break; }  // chosen card by card
                if (BestTeam) yield return "--best";  // the proposed models, downloading what is missing
                if (videoAsked) { yield return "--video"; yield return "auto"; }  // MiniMax H3 where the card runs it
                if (imageAsked) { yield return "--image"; yield return "auto"; }
                yield break;
            }
            // Fortissimo: without a model chosen, the engine picks the largest one the PCs hold together
            if (Fortissimo) { yield return "--mode"; yield return "fortissimo"; }
            if (!string.IsNullOrEmpty(ModelId)) { yield return "--model"; yield return ModelId!; }
            if (boostAsked) yield return "--boost";
            if (contextAsked != null) { yield return "--ctx"; yield return contextAsked.Value.ToString(); }
            if (seeAsked) yield return "--see";
            else if (ownEngineAsked) { yield return "--engine"; yield return "auto"; }
        }

        /// <summary>The model to start reads pictures (the state's <c>vision</c>); set before each start.</summary>
        public bool Sees { get; set; }
        bool seeAsked;

        bool ownEngineAsked;
        bool videoAsked;
        bool imageAsked;
        int? videoSecondsAsked;
        string? teamAsked;
        /// <summary>GPUEnsemble's own engine runs this model (the engine's "note: beta: GPUEnsemble's own engine runs ..." line).</summary>
        public bool OwnEngine { get; private set; }
        /// <summary>The own engine was asked for but did not start, so llama.cpp runs the model: why (<see cref="Lines.FailureCause"/>), "" when the log does not say, null when it did not happen.</summary>
        public string? OwnEngineFellBack { get; private set; }
        /// <summary>
        /// Whether this run reads pictures (<c>up --see</c>, from its "note: pictures: ..." lines): "gpu" (the picture
        /// reader is on a card), "cpu" (it runs on the CPU so that the model keeps the card), "none" (asked for, but
        /// the model started without its reader: "note: --see: ..."), null when it was not asked for.
        /// </summary>
        public string? Pictures { get; private set; }
        List<string> skipAsked = new List<string>();

        int? contextAsked;
        /// <summary>The context length this run started with (from its command line), else null.</summary>
        public int? Context { get; private set; }

        bool boostAsked;
        /// <summary>This run is conductor mode (<see cref="Settings.Conductor"/> when it started).</summary>
        public bool Conductor { get; private set; }
        /// <summary>This run is Fortissimo mode (<see cref="Settings.Fortissimo"/> when it started).</summary>
        public bool Fortissimo { get; private set; }
        /// <summary>Conductor mode with the best-ranked models (<c>--best</c>) instead of the downloaded ones first; set before each start.</summary>
        public bool BestTeam { get; set; }
        /// <summary>The engine said the clocks are locked for this run (<c>boost: on</c>).</summary>
        public bool Boosted { get; private set; }
        /// <summary>Why boost mode was asked for but is not on this run (the engine's note), else "".</summary>
        public string BoostNote { get; private set; } = "";

        /// <summary>When this run started: Home shows how long the start has taken.</summary>
        public DateTime StartedAt { get; private set; }
        /// <summary>What the start is doing now (<see cref="Lines.Phase"/>), "" before its first such line.</summary>
        public string Phase { get; private set; } = "";
        /// <summary>The model this run started (its "starting ... with NAME" line), null before that line.</summary>
        public string? ThisRunModel { get; private set; }

        protected override void OnStart()
        {
            StartedAt = DateTime.Now;
            Phase = "";
            ThisRunModel = null;
            Conductor = Settings.Conductor;
            Fortissimo = Settings.Fortissimo;
            seeAsked = Settings.See && Sees && !Conductor && !Fortissimo;
            boostAsked = Settings.Boost && !Conductor && !Fortissimo;  // (its Home card has no boost choice)
            contextAsked = Conductor ? null : Settings.Context;
            ownEngineAsked = Settings.OwnEngine && !Fortissimo;  // (Fortissimo runs on llama.cpp)
            videoAsked = Conductor && Settings.Video;
            imageAsked = Conductor && Settings.Image;
            videoSecondsAsked = Conductor ? Settings.VideoSeconds : null;
            teamAsked = Conductor && Settings.HandTeam ? TeamChoice.TeamPath : null;
            OwnEngine = false;
            OwnEngineFellBack = null;
            Pictures = null;
            skipAsked = Settings.SkipArgs().ToList();
            Context = null;
            Boosted = false;
            BoostNote = "";
        }

        protected override void OnLine(string line)
        {
            var phase = Lines.Phase(line);
            if (phase != null) Phase = phase;  // (Home reads it each second while the model starts: no redraw here)
            if (line.StartsWith("boost: on", StringComparison.Ordinal)) { Boosted = true; Raise(); return; }
            if (line.StartsWith("note: --boost: ", StringComparison.Ordinal)) { BoostNote = line.Substring(15); Raise(); return; }
            if (line.StartsWith("note: beta: GPUEnsemble's own engine runs", StringComparison.Ordinal)) { OwnEngine = true; Raise(); return; }
            // (the engine did not start, and llama.cpp takes over: cli._up)
            if (line.StartsWith("note: GPUEnsemble's own engine did not start", StringComparison.Ordinal))
            {
                OwnEngine = false;
                OwnEngineFellBack = Lines.FailureCause(Log) ?? "";
                Raise();
                return;
            }
            // (cli._up: the reader goes beside the model on its card, or on the CPU where the card has no room to spare)
            if (line.StartsWith("note: pictures: the picture reader runs on the CPU", StringComparison.Ordinal)) { Pictures = "cpu"; Raise(); return; }
            if (line.StartsWith("note: pictures: ", StringComparison.Ordinal)) { if (Pictures == null) Pictures = "gpu"; Raise(); return; }
            if (line.StartsWith("note: --see: ", StringComparison.Ordinal)) { Pictures = "none"; Raise(); return; }
            var ctx = Lines.Context(line);
            if (ctx != null) { Context = ctx; Raise(); }
            var name = Lines.Starting(line);
            if (name != null) { RunningModel = ThisRunModel = name; State = RunState.Starting; Raise(); return; }
            var url = Lines.Ready(line);
            if (url != null) { ChatUrl = url; State = RunState.Ready; Raise(); }
        }

        /// <summary>For pictures of a running model with <c>--state</c> (<c>--monitor FILE</c>): ready, with nothing started.</summary>
        public void Pretend(bool conductor, string? model)
        {
            Conductor = conductor;
            RunningModel = model;
            State = RunState.Ready;
        }
    }

    /// <summary><c>pull ID</c>: downloads one model.</summary>
    sealed class PullService : Service
    {
        public PullService(string id) { Id = id; }
        public string Id { get; }
        protected override IEnumerable<string> Args() { yield return "pull"; yield return Id; }
    }

    /// <summary>
    /// <c>worker --lan --cache --serve [--trust-lan]</c>: lends this PC's GPUs; asks the user about each new main PC,
    /// except those on the home LAN (with <see cref="Settings.TrustLan"/>) or on the same Tailscale account.
    /// </summary>
    sealed class WorkerService : Service
    {
        readonly List<KeyValuePair<string, string>> asking = new List<KeyValuePair<string, string>>();
        readonly List<KeyValuePair<string, string>> linked = new List<KeyValuePair<string, string>>();
        readonly Dictionary<string, int> users = new Dictionary<string, int>();
        readonly List<string> notes = new List<string>();

        /// <summary>Main PCs that asked to use these GPUs and were neither let in nor refused: (name, address).</summary>
        public KeyValuePair<string, string>[] Asking { get { lock (asking) return asking.ToArray(); } }

        /// <summary>Main PCs let in without asking in this run (home LAN or Tailscale): (name, address).</summary>
        public KeyValuePair<string, string>[] Linked { get { lock (linked) return linked.ToArray(); } }

        /// <summary>Addresses of the PCs using these GPUs right now (connected through the gate, or running a model here).</summary>
        public string[] Users { get { lock (users) return new List<string>(users.Keys).ToArray(); } }

        /// <summary>Whether another PC uses these GPUs now: stopping the worker would end its model.</summary>
        public bool InUse { get { lock (users) return Running && users.Count > 0; } }

        /// <summary>What keeps other PCs from reaching this one (Windows' network profile, the firewall).</summary>
        public string[] Notes { get { lock (notes) return notes.ToArray(); } }

        /// <summary>The name a PC gave when it asked or was let in, else its address.</summary>
        public string NameOf(string address)
        {
            lock (linked) foreach (var a in linked) if (a.Value == address) return a.Key;
            lock (asking) foreach (var a in asking) if (a.Value == address) return a.Key;
            return address;
        }

        protected override IEnumerable<string> Args()
        {
            yield return "worker";
            yield return "--lan";
            yield return "--cache";
            yield return "--serve";
            if (Settings.TrustLan) yield return "--trust-lan";
            if (Settings.LendRam) yield return "--lend-ram";  // for a main PC in Fortissimo mode
        }

        string startedWith = "";

        /// <summary>
        /// Whether the running worker was started with other settings than the app holds now (say "lend RAM too"
        /// turned on while lending): it reads them only as it starts, so it has to start again for them to apply.
        /// </summary>
        public bool Stale => Running && startedWith != string.Join(" ", Args());

        protected override void OnStart()
        {
            startedWith = string.Join(" ", Args());
            lock (asking) asking.Clear();
            lock (linked) linked.Clear();
            lock (users) users.Clear();
            lock (notes) notes.Clear();
        }

        protected override void OnLine(string line)
        {
            if (State == RunState.Starting && line.StartsWith("Ctrl+C stops it", StringComparison.Ordinal)) { State = RunState.Ready; Raise(); }
            if (Lines.Asks(line, out var name, out var address))
            {
                lock (asking)
                {
                    asking.RemoveAll(a => a.Value == address);
                    asking.Add(new KeyValuePair<string, string>(name, address));
                }
                if (State == RunState.Starting) State = RunState.Ready;
                Raise();
            }
            else if (Lines.Linked(line, out name, out address, out _))
            {
                lock (linked)
                {
                    linked.RemoveAll(a => a.Value == address);
                    linked.Add(new KeyValuePair<string, string>(name, address));
                }
                Raise();
            }
            else if (Lines.Using(line, out address, out var starts, out var runsModel))
            {
                // A model this PC runs for another counts once more, on top of that PC's connections.
                lock (users)
                {
                    users.TryGetValue(address, out var n);
                    n += starts ? 1 : -1;
                    if (n > 0) users[address] = n; else users.Remove(address);
                }
                Raise();
            }
            else if (Lines.Unreachable(line) is string note)
            {
                lock (notes) if (!notes.Contains(note)) notes.Add(note);
                Raise();
            }
        }

        /// <summary>Lets that PC in (the worker remembers it), as typing <c>allow ADDRESS</c> in its window does.</summary>
        public void Allow(string address)
        {
            Send("allow " + address);
            Forget(address);
        }

        /// <summary>Refuses that PC from now on, also one let in without asking (remembered, as <c>deny ADDRESS</c>).</summary>
        public void Deny(string address)
        {
            Send("deny " + address);
            lock (linked) linked.RemoveAll(a => a.Value == address);
            Forget(address);
        }

        public void Forget(string address)
        {
            lock (asking) asking.RemoveAll(a => a.Value == address);
            Raise();
        }
    }

    /// <summary>
    /// <c>monitor --json --every 2</c> while a model runs: the real speed and each card's memory, heat,
    /// clocks and load (see the planner's monitor.py, the contract between the two). One process, one line
    /// per reading; it ends with the model or the app.
    /// </summary>
    sealed class MonitorService
    {
        ChildProcess? child;
        public Dictionary<string, object>? Last { get; private set; }
        public event Action? Updated;
        public bool Running => child != null && !child.HasExited;

        public void Start()
        {
            if (Running || Engine.StateFile != null) return;
            Last = null;
            var p = new ChildProcess(Engine.StartInfo(new[] { "monitor", "--json", "--every", "2" }));
            p.Output += line =>
            {
                try
                {
                    if (new JavaScriptSerializer().DeserializeObject(line) is Dictionary<string, object> d && ReferenceEquals(child, p))
                    {
                        Last = d;
                        Updated?.Invoke();
                    }
                }
                catch (Exception) { }  // a line that is not a reading
            };
            p.Error += _ => { };
            child = p;
            try { p.Start(); p.StandardInput.Close(); }
            catch (Exception) { child = null; }
        }

        /// <summary>For pictures with <c>--state</c> (<c>--monitor FILE</c>): a reading from a file instead of the monitor.</summary>
        public void Pretend(Dictionary<string, object> reading) => Last = reading;

        public void Stop()
        {
            var p = child;
            child = null;
            Last = null;
            p?.Stop();
        }

        /// <summary>
        /// The reading of a card by its nvidia-smi number on its own PC: of this PC when <paramref name="endpoint"/>
        /// is null, else of the other PC whose worker is there (or, when the model was started through another of
        /// its addresses, of the PC named <paramref name="pc"/>). The worker of the other PC tells it.
        /// </summary>
        public Dictionary<string, object>? Gpu(int index, string? endpoint = null, string? pc = null)
        {
            if (Last == null || !Last.TryGetValue("gpus", out var v) || !(v is object[] a)) return null;
            Dictionary<string, object>? byPc = null;
            foreach (var o in a)
            {
                if (!(o is Dictionary<string, object> g) || !g.TryGetValue("index", out var i) || i == null || Convert.ToInt32(i) != index) continue;
                var rpc = g.TryGetValue("rpc", out var r) && r != null ? r.ToString() : null;
                if (endpoint == null)
                {
                    if (rpc == null) return g;
                }
                else if (rpc == endpoint) return g;
                else if (rpc != null && byPc == null && !string.IsNullOrEmpty(pc) && g.TryGetValue("pc", out var p) && p != null && p.ToString() == pc) byPc = g;
            }
            return byPc;
        }
    }
}
