using System.Diagnostics;
using System.Text.Json;
using KaraokeEngine.Utils;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.Windows.AI.MachineLearning;

namespace KaraokeEngine.Ai;

/// <summary>One way to run the MDX models: an ONNX Runtime execution provider on one device, with FP16 or FP32 weights.</summary>
internal sealed record AcceleratorCandidate(string EpName, string DeviceType, string DeviceName, uint VendorId, uint DeviceId, bool Fp16)
{
    public string Key => $"{EpName}|{DeviceType}|{VendorId:x4}:{DeviceId:x4}|{(Fp16 ? "fp16" : "fp32")}";
    public bool IsCpu => DeviceType == "CPU";
    public bool IsNpu => DeviceType == "NPU";

    /// <summary>Short name shown in the plugin status line, e.g. "TensorRT-RTX FP16" or "OpenVINO NPU FP16".</summary>
    public string Label
    {
        get
        {
            string ep = EpName switch
            {
                "NvTensorRTRTXExecutionProvider" => "TensorRT-RTX",
                "DmlExecutionProvider" => "DirectML",
                "OpenVINOExecutionProvider" => "OpenVINO",
                "QNNExecutionProvider" => "QNN",
                "VitisAIExecutionProvider" => "VitisAI",
                "MIGraphXExecutionProvider" => "MIGraphX",
                "CPUExecutionProvider" => "CPU",
                _ => EpName.Replace("ExecutionProvider", ""),
            };
            // Multi-device EPs (OpenVINO, QNN, VitisAI) need the device to say what is running
            bool showDevice = ep is "OpenVINO" or "QNN" or "VitisAI";
            return ep + (showDevice ? " " + DeviceType : "") + (Fp16 ? " FP16" : "");
        }
    }
}

internal sealed class AcceleratorResult
{
    public string Key { get; set; } = "";
    public string Label { get; set; } = "";
    public bool Ok { get; set; }
    public double LoadMs { get; set; }
    public double RunMs { get; set; }
    public double RelErrDb { get; set; }
    public string? Error { get; set; }
    /// <summary>Failed with an exception (VRAM/OOM, driver reset, busy NPU): retried at the next benchmark, not blacklisted.</summary>
    public bool Transient { get; set; }
}

internal sealed class AcceleratorProfile
{
    public string Fingerprint { get; set; } = "";
    public DateTime CreatedUtc { get; set; }
    public List<AcceleratorResult> Results { get; set; } = new();
}

/// <summary>
/// Picks the fastest accurate backend for this PC. Windows ML supplies the execution providers: DirectML and CPU
/// always, plus certified vendor EPs it downloads on demand (NVIDIA TensorRT-RTX, Intel OpenVINO for CPU/GPU/NPU,
/// Qualcomm QNN for the Snapdragon X NPU, AMD VitisAI for the Ryzen AI NPU). On the first model load, and again
/// whenever the hardware, EP set or model changes, every candidate runs one denoise-sized KARA_2 chunk. The result
/// is checked against the CPU FP32 output and the ranking is saved to accelerator.json.
/// </summary>
internal static class AcceleratorSelector
{
    private const int BenchBatch = 2;              // the denoise layout: [x, -x]
    private const double MaxRelErrDb = -30.0;      // FP16 measures about -39 dB; worse means a broken or lossy backend
    private const double NpuPreferFactor = 1.5;    // an NPU within 1.5x of the fastest wins: it frees the GPU and saves power
    private const double NpuPreferMaxMs = 1000.0;  // ...but only while it stays far below the 5.9 s chunk length

    private static readonly SemaphoreSlim BenchGate = new(1, 1);
    private static readonly object InitLock = new();
    private static Task? _initTask;
    private static Task? _downloadTask;
    private static AcceleratorProfile? _profile;
    private static int _refreshRunning;
    private static readonly TimeSpan InitTimeout = TimeSpan.FromSeconds(15);

    public static string ProfilePath => Path.Combine(Logger.AppDirectory, "accelerator.json");
    private static string CacheDir(string name) => Path.Combine(Logger.AppDirectory, "ep-cache", name);

    /// <summary>Registers the Windows ML EPs already on this PC, then downloads missing certified EPs in the background.</summary>
    public static Task InitializeAsync()
    {
        lock (InitLock)
        {
            return _initTask ??= Task.Run(async () =>
            {
                try
                {
                    var catalog = ExecutionProviderCatalog.GetDefault();
                    var registered = await catalog.RegisterCertifiedAsync();
                    Logger.Info($"Windows ML: registered {registered.Count} installed EP(s): {string.Join(", ", registered.Select(p => p.Name))}");

                    bool noDownload = string.Equals(Environment.GetEnvironmentVariable("KARAOKE_NO_EP_DOWNLOAD"), "1", StringComparison.Ordinal);
                    bool missing = catalog.FindAllProviders().Any(p => p.ReadyState != ExecutionProviderReadyState.Ready
                                                                        && p.Certification == ExecutionProviderCertification.Certified);
                    if (missing && !noDownload)
                    {
                        // The catalog only offers EPs for hardware this PC has (e.g. TensorRT-RTX on NVIDIA RTX)
                        string names = string.Join(" + ", catalog.FindAllProviders()
                            .Where(p => p.ReadyState != ExecutionProviderReadyState.Ready && p.Certification == ExecutionProviderCertification.Certified)
                            .Select(p => FriendlyEpName(p.Name)));
                        _downloadTask = Task.Run(async () =>
                        {
                            int job = DownloadNotifier.Begin($"Installing {names}",
                                "One-time hardware acceleration package for your PC");
                            try
                            {
                                var op = catalog.EnsureAndRegisterCertifiedAsync();
                                op.Progress = (_, p) =>
                                {
                                    double frac = p > 1.0 ? p / 100.0 : p; // reported as 0-1 or 0-100 depending on build
                                    DownloadNotifier.Report(job, frac, $"{frac:P0}  ·  one-time hardware acceleration package");
                                };
                                var all = await op;
                                Logger.Info($"Windows ML: certified EPs ready: {string.Join(", ", all.Select(p => p.Name))}");
                                DownloadNotifier.End(job, $"Hardware acceleration ready: {names}");
                            }
                            catch (Exception ex)
                            {
                                Logger.Warn($"Windows ML EP download failed (DirectML/CPU still available): {ex.Message}");
                                DownloadNotifier.End(job, "Accelerator install failed: using DirectML / CPU", ok: false);
                            }
                        });
                    }
                }
                catch (Exception ex)
                {
                    // Older Windows builds have no EP catalog; DirectML and CPU are built into the bundled ORT
                    Logger.Warn($"Windows ML EP catalog unavailable, using DirectML/CPU: {ex.Message}");
                }
            });
        }
    }

    private static string FriendlyEpName(string ep) => ep switch
    {
        "NvTensorRTRTXExecutionProvider" => "NVIDIA TensorRT-RTX",
        "OpenVINOExecutionProvider" => "Intel OpenVINO",
        "QNNExecutionProvider" => "Qualcomm QNN",
        "VitisAIExecutionProvider" => "AMD Ryzen AI",
        "MIGraphXExecutionProvider" => "AMD MIGraphX",
        _ => ep.Replace("ExecutionProvider", ""),
    };

    /// <summary>Whether this PC has any GPU or NPU backend (decides if the FP16 models are worth downloading).</summary>
    public static bool HasGpuOrNpu() => EnumerateDevices().Any(d => !d.Candidate.IsCpu);

    /// <summary>Waits for a running EP download (self-test / --benchmark only; the engine never blocks on it).</summary>
    public static async Task WaitForEpDownloadAsync(TimeSpan timeout)
    {
        await InitializeAsync().ConfigureAwait(false);
        Task? download = _downloadTask;
        if (download != null) await Task.WhenAny(download, Task.Delay(timeout)).ConfigureAwait(false);
    }

    private static List<(AcceleratorCandidate Candidate, OrtEpDevice Device)> EnumerateDevices()
    {
        var list = new List<(AcceleratorCandidate, OrtEpDevice)>();
        IReadOnlyList<OrtEpDevice> devices;
        try { devices = OrtEnv.Instance().GetEpDevices(); }
        catch (Exception ex)
        {
            Logger.Warn($"ORT EP device enumeration failed: {ex.Message}");
            return list;
        }

        foreach (var d in devices)
        {
            // "OpenVINOExecutionProvider.AUTO" lets OpenVINO pick the device itself: redundant with the per-device entries
            if (d.EpName.Contains('.')) continue;
            if (d.EpName == "WebGpuExecutionProvider") continue;

            var hw = d.HardwareDevice;
            string type = hw.Type.ToString();
            string name = hw.Metadata.Entries.TryGetValue("Description", out var desc) ? desc : hw.Vendor;
            bool fp16 = hw.Type != OrtHardwareDeviceType.CPU;
            list.Add((new AcceleratorCandidate(d.EpName, type, name, hw.VendorId, hw.DeviceId, fp16), d));
        }
        return list;
    }

    /// <summary>Order used before (or without) a benchmark: discrete-GPU EPs, then NPUs, then other GPUs, then CPU.</summary>
    private static int HeuristicRank(AcceleratorCandidate c, OrtEpDevice d)
    {
        bool discrete = d.HardwareDevice.Metadata.Entries.TryGetValue("Discrete", out var disc) && disc == "1";
        return (c.EpName, c.DeviceType) switch
        {
            ("NvTensorRTRTXExecutionProvider", _) => 0,
            ("DmlExecutionProvider", "GPU") when discrete => 1,
            ("MIGraphXExecutionProvider", _) => 1,
            (_, "NPU") => 2,
            ("DmlExecutionProvider", _) => 3,
            ("OpenVINOExecutionProvider", "GPU") => 4,
            ("OpenVINOExecutionProvider", "CPU") => 5,
            ("CPUExecutionProvider", _) => 6,
            _ => 7,
        };
    }

    private static string Fingerprint(List<(AcceleratorCandidate Candidate, OrtEpDevice Device)> devices)
    {
        string ort;
        try { ort = OrtEnv.Instance().GetVersionString(); } catch { ort = "?"; }
        string model = ModelCatalog.IsModelInstalled("karaoke") ? ModelCatalog.GetModelHash8("karaoke") : "none";
        // FP16 file size, not just presence: a republished FP16 asset triggers a new benchmark
        long fp16 = ModelCatalog.HasFp16Model("karaoke") ? new FileInfo(ModelCatalog.GetFp16ModelPath("karaoke")).Length : 0;
        var keys = devices.Select(d => d.Candidate.Key).OrderBy(k => k, StringComparer.Ordinal);
        return $"v2;ort={ort};model={model};fp16={fp16};{string.Join(";", keys)}";
    }

    /// <summary>
    /// Benchmarks every backend once per hardware/EP/model combination. Blocks only on the very first run (no profile
    /// at all). When a profile exists but is stale (an EP or the FP16 model arrived in the background), loads keep
    /// using it and a fresh benchmark runs in the background; its ranking applies from the next model load.
    /// </summary>
    public static async Task EnsureProfileAsync(bool force, CancellationToken ct)
    {
        try
        {
            // The EP catalog goes through the Store/AppX services: never let a hung call block model loading
            await InitializeAsync().WaitAsync(InitTimeout, ct).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            Logger.Warn("Windows ML EP registration is slow; continuing with the EPs available now (DirectML/CPU)");
        }

        await BenchGate.WaitAsync(ct).ConfigureAwait(false);
        bool startRefresh = false;
        string fp;
        List<(AcceleratorCandidate Candidate, OrtEpDevice Device)> devices;
        try
        {
            devices = EnumerateDevices();
            fp = Fingerprint(devices);
            if (!force)
            {
                if (_profile?.Fingerprint == fp) return;
                var saved = _profile ?? LoadProfile();
                if (saved?.Fingerprint == fp)
                {
                    _profile = saved;
                    return;
                }
                if (saved != null)
                {
                    _profile = saved; // stale but still a good ranking for the devices it knows
                    startRefresh = true;
                }
            }

            if (!startRefresh)
            {
                if (!ModelCatalog.IsModelInstalled("karaoke")) return; // benchmark needs KARA_2; heuristic order until then
                _profile = await Task.Run(() => RunBenchmark(devices, fp, ct), ct).ConfigureAwait(false);
                SaveProfile(_profile);
                return;
            }
        }
        finally
        {
            BenchGate.Release();
        }

        if (ModelCatalog.IsModelInstalled("karaoke") && Interlocked.CompareExchange(ref _refreshRunning, 1, 0) == 0)
        {
            Logger.Info("Hardware, EPs or models changed: re-benchmarking in the background (the current ranking stays in use)");
            _ = Task.Run(async () =>
            {
                try
                {
                    await BenchGate.WaitAsync().ConfigureAwait(false);
                    try
                    {
                        var fresh = RunBenchmark(devices, fp, CancellationToken.None);
                        _profile = fresh;
                        SaveProfile(fresh);
                    }
                    finally
                    {
                        BenchGate.Release();
                    }
                }
                catch (Exception ex)
                {
                    Logger.Warn($"Background re-benchmark failed: {ex.Message}");
                }
                finally
                {
                    Interlocked.Exchange(ref _refreshRunning, 0);
                }
            });
        }
    }

    /// <summary>The backends to try in order. useGpu=false keeps to CPU devices (OpenVINO CPU, ORT CPU).</summary>
    public static List<(AcceleratorCandidate Candidate, OrtEpDevice Device)> RankForLoad(bool useGpu)
    {
        var devices = EnumerateDevices()
            .Where(d => useGpu || d.Candidate.IsCpu)
            .Where(d => d.Candidate.EpName != "CPUExecutionProvider") // plain CPU is the separator's own last resort
            .ToList();

        var profile = _profile;
        var ranked = new List<(AcceleratorCandidate, OrtEpDevice, double)>();
        foreach (var (cand, dev) in devices)
        {
            // A profile entry may say this device only works in FP32
            var res16 = profile?.Results.FirstOrDefault(r => r.Key == cand.Key);
            var c32 = cand with { Fp16 = false };
            var res32 = profile?.Results.FirstOrDefault(r => r.Key == c32.Key);

            bool untested16 = res16 == null || res16.Transient;
            bool untested32 = res32 == null || res32.Transient;
            if (res16 is { Ok: true } && cand.Fp16) ranked.Add((cand, dev, res16.RunMs));
            else if (res32 is { Ok: true }) ranked.Add((c32, dev, res32.RunMs));
            else if (profile == null || (untested16 && untested32)) ranked.Add((cand, dev, 1e6 + HeuristicRank(cand, dev)));
            // failed the accuracy check (wrong or NaN output): skipped until the next benchmark
        }

        ranked.Sort((a, b) => a.Item3.CompareTo(b.Item3));
        if (profile != null && ranked.Count > 1)
        {
            double best = ranked[0].Item3;
            int npu = ranked.FindIndex(r => r.Item1.IsNpu && r.Item3 < 1e6);
            // A discrete GPU's lead counts double on whole-track pre-separation (40 chunks, Inst ~1.5x heavier):
            // the NPU is preferred only over integrated GPUs and CPUs
            bool fastestIsDiscrete = ranked[0].Item2.HardwareDevice.Metadata.Entries.TryGetValue("Discrete", out var disc) && disc == "1";
            if (npu > 0 && !fastestIsDiscrete && ranked[npu].Item3 <= best * NpuPreferFactor && ranked[npu].Item3 <= NpuPreferMaxMs)
            {
                var n = ranked[npu];
                ranked.RemoveAt(npu);
                ranked.Insert(0, n);
            }
        }
        return ranked.Select(r => (r.Item1, r.Item2)).ToList();
    }

    public static SessionOptions CreateSessionOptions(AcceleratorCandidate cand, OrtEpDevice device, int batch, bool withEpOptions = true)
    {
        bool dml = cand.EpName == "DmlExecutionProvider";
        var opts = new SessionOptions
        {
            // DirectML requires no memory pattern and sequential execution
            EnableMemoryPattern = !dml,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR,
        };
        try
        {
        // A fixed batch lets DirectML/TensorRT build one static plan instead of a dynamic-shape one
        opts.AddFreeDimensionOverrideByName("batch_size", batch);

        var epOptions = new Dictionary<string, string>();
        if (withEpOptions)
        {
            switch (cand.EpName)
            {
                case "NvTensorRTRTXExecutionProvider":
                    // Persist JIT-compiled kernels: later session builds drop from ~5 s to well under 1 s
                    Directory.CreateDirectory(CacheDir("trt-rtx"));
                    epOptions["nv_runtime_cache_path"] = CacheDir("trt-rtx");
                    break;
                case "OpenVINOExecutionProvider":
                    Directory.CreateDirectory(CacheDir("openvino"));
                    epOptions["cache_dir"] = CacheDir("openvino");
                    break;
                case "QNNExecutionProvider":
                    epOptions["htp_performance_mode"] = "burst";
                    break;
            }
        }
        opts.AppendExecutionProvider(OrtEnv.Instance(), new[] { device }, epOptions);
        return opts;
        }
        catch
        {
            opts.Dispose();
            throw;
        }
    }

    public static InferenceSession CreateSession(string modelPath, AcceleratorCandidate cand, OrtEpDevice device, int batch)
    {
        try
        {
            using var opts = CreateSessionOptions(cand, device, batch, withEpOptions: true);
            return new InferenceSession(modelPath, opts);
        }
        catch (Exception ex) when (cand.EpName is "NvTensorRTRTXExecutionProvider" or "OpenVINOExecutionProvider" or "QNNExecutionProvider"
                                   && (ex.Message.Contains("option", StringComparison.OrdinalIgnoreCase)
                                       || ex.Message.Contains("key", StringComparison.OrdinalIgnoreCase)))
        {
            // An EP build that rejects a tuning option still runs fine without it
            Logger.Warn($"{cand.Label}: retrying without EP options ({ex.Message.Split('\n')[0]})");
            using var opts = CreateSessionOptions(cand, device, batch, withEpOptions: false);
            return new InferenceSession(modelPath, opts);
        }
    }

    private static AcceleratorProfile RunBenchmark(List<(AcceleratorCandidate Candidate, OrtEpDevice Device)> devices, string fingerprint, CancellationToken ct)
    {
        string fp32Path = ModelCatalog.GetModelPath("karaoke");
        string? fp16Path = ModelCatalog.HasFp16Model("karaoke") ? ModelCatalog.GetFp16ModelPath("karaoke") : null;
        var profile = new AcceleratorProfile { Fingerprint = fingerprint, CreatedUtc = DateTime.UtcNow };
        Logger.Info($"Benchmarking {devices.Count} backend(s) for this PC (first run or hardware change)...");

        // Spectrogram-like input: heavy-tailed magnitudes, and the denoise layout [x, -x]
        int dimF, dimT;
        using (var probe = new InferenceSession(fp32Path))
        {
            int[] dims = probe.InputMetadata.First().Value.Dimensions;
            dimF = dims[2] > 0 ? dims[2] : 2048;
            dimT = dims[3] > 0 ? dims[3] : 256;
        }
        int half = 4 * dimF * dimT;
        float[] input = new float[BenchBatch * half];
        var rng = new Random(1234);
        for (int i = 0; i < half; i++)
        {
            float v = (float)((rng.NextDouble() * 2 - 1) * Math.Exp(-rng.NextDouble() * 6));
            input[i] = v;
            input[half + i] = -v;
        }
        Float16[] input16 = input.Select(v => (Float16)v).ToArray();
        long[] shape = { BenchBatch, 4, dimF, dimT };

        float[]? reference = null;
        var order = devices
            .OrderBy(d => d.Candidate.EpName == "CPUExecutionProvider" ? 0 : 1) // CPU FP32 first: it is the accuracy reference
            .ThenBy(d => HeuristicRank(d.Candidate, d.Device))
            .ToList();

        foreach (var (cand0, dev) in order)
        {
            ct.ThrowIfCancellationRequested();
            var tries = new List<AcceleratorCandidate>();
            if (cand0.Fp16 && fp16Path != null) tries.Add(cand0);
            tries.Add(cand0 with { Fp16 = false });

            foreach (var cand in tries)
            {
                var res = new AcceleratorResult { Key = cand.Key, Label = $"{cand.Label} ({cand.DeviceName})" };
                try
                {
                    var loadSw = Stopwatch.StartNew();
                    using var session = CreateSession(cand.Fp16 ? fp16Path! : fp32Path, cand, dev, BenchBatch);
                    res.LoadMs = loadSw.Elapsed.TotalMilliseconds;

                    string inName = session.InputMetadata.Keys.First();
                    bool ioFp16 = session.InputMetadata.First().Value.ElementDataType == TensorElementType.Float16;
                    using var inValue = ioFp16 ? OrtValue.CreateTensorValueFromMemory(input16, shape) : OrtValue.CreateTensorValueFromMemory(input, shape);
                    using var runOpts = new RunOptions();

                    float[] RunOnce()
                    {
                        using var outs = session.Run(runOpts, new[] { inName }, new[] { inValue }, session.OutputNames);
                        return ioFp16
                            ? outs[0].GetTensorDataAsSpan<Float16>().ToArray().Select(h => (float)h).ToArray()
                            : outs[0].GetTensorDataAsSpan<float>().ToArray();
                    }

                    // CPU EP: one untimed-warm-up-free run. It is only the accuracy reference (never selected).
                    bool cpuReference = cand.EpName == "CPUExecutionProvider";
                    var firstSw = Stopwatch.StartNew();
                    float[] output = RunOnce(); // warm-up: kernel compile / plan build
                    double best = cpuReference ? firstSw.Elapsed.TotalMilliseconds : double.MaxValue;
                    int runs = cpuReference ? 0 : cand.IsCpu ? 1 : 3;
                    for (int r = 0; r < runs; r++)
                    {
                        var sw = Stopwatch.StartNew();
                        output = RunOnce();
                        best = Math.Min(best, sw.Elapsed.TotalMilliseconds);
                    }
                    res.RunMs = best;

                    bool finite = true;
                    for (int i = 0; i < output.Length; i++)
                    {
                        if (!float.IsFinite(output[i])) { finite = false; break; }
                    }
                    if (cpuReference && finite) reference = output;

                    if (!finite)
                    {
                        res.Ok = false;
                        res.Error = "NaN/Inf output";
                    }
                    else if (reference == null)
                    {
                        // CPU reference failed (e.g. low RAM): accept on finiteness alone
                        res.Ok = true;
                        res.Error = "unverified (no CPU reference)";
                    }
                    else
                    {
                        double err = 0, refEnergy = 0;
                        for (int i = 0; i < output.Length; i++)
                        {
                            double e = output[i] - reference[i];
                            err += e * e;
                            refEnergy += (double)reference[i] * reference[i];
                        }
                        res.RelErrDb = 10 * Math.Log10(err / Math.Max(1e-30, refEnergy) + 1e-30);
                        res.Ok = res.RelErrDb <= MaxRelErrDb;
                        if (!res.Ok) res.Error = $"inaccurate ({res.RelErrDb:F1} dB)";
                    }
                }
                catch (Exception ex)
                {
                    res.Ok = false;
                    res.Transient = true;
                    res.Error = ex.Message.Split('\n')[0];
                }

                profile.Results.Add(res);
                Logger.Info(res.Ok
                    ? $"  {res.Label,-58} {res.RunMs,8:F1} ms/chunk  load {res.LoadMs / 1000.0,5:F1} s  err {res.RelErrDb,6:F1} dB"
                    : $"  {res.Label,-58} unusable: {res.Error}");
                if (res.Ok) break; // FP16 worked: no need to also time FP32 on this device
            }
        }

        var winner = profile.Results.Where(r => r.Ok).OrderBy(r => r.RunMs).FirstOrDefault();
        Logger.Info(winner != null ? $"Fastest backend: {winner.Label} ({winner.RunMs:F0} ms per denoised chunk)" : "No backend passed the benchmark; using CPU");
        return profile;
    }

    /// <summary>
    /// One inference on spectrogram-like noise: output must be finite and non-silent. Guards models the benchmark
    /// never ran (Inst_HQ_3 inherits KARA_2's per-device verdict) against backends that quietly break them.
    /// </summary>
    public static bool QuickSanityCheck(InferenceSession session, int batch)
    {
        try
        {
            var meta = session.InputMetadata.First();
            int[] dims = meta.Value.Dimensions;
            int dimF = dims[2] > 0 ? dims[2] : 2048, dimT = dims[3] > 0 ? dims[3] : 256;
            int len = batch * 4 * dimF * dimT;
            var rng = new Random(99);
            float[] x = new float[len];
            for (int i = 0; i < len; i++) x[i] = (float)((rng.NextDouble() * 2 - 1) * Math.Exp(-rng.NextDouble() * 6));
            long[] shape = { batch, 4, dimF, dimT };
            bool fp16 = meta.Value.ElementDataType == TensorElementType.Float16;
            using var input = fp16 ? OrtValue.CreateTensorValueFromMemory(x.Select(v => (Float16)v).ToArray(), shape)
                                   : OrtValue.CreateTensorValueFromMemory(x, shape);
            using var runOpts = new RunOptions();
            using var outs = session.Run(runOpts, new[] { meta.Key }, new[] { input }, session.OutputNames);
            double energy = 0;
            if (fp16)
            {
                foreach (var h in outs[0].GetTensorDataAsSpan<Float16>()) { float v = (float)h; if (!float.IsFinite(v)) return false; energy += v * v; }
            }
            else
            {
                foreach (float v in outs[0].GetTensorDataAsSpan<float>()) { if (!float.IsFinite(v)) return false; energy += v * v; }
            }
            return energy > 1e-6;
        }
        catch (Exception ex)
        {
            Logger.Warn($"Sanity check failed: {ex.Message.Split('\n')[0]}");
            return false;
        }
    }

    /// <summary>Human-readable benchmark table for --benchmark and the self-test.</summary>
    public static IEnumerable<string> DescribeProfile()
    {
        var p = _profile;
        if (p == null) { yield return "(no benchmark yet)"; yield break; }
        foreach (var r in p.Results.OrderBy(r => r.Ok ? r.RunMs : double.MaxValue))
            yield return r.Ok ? $"{r.Label,-60} {r.RunMs,8:F1} ms  err {r.RelErrDb,6:F1} dB" : $"{r.Label,-60} unusable: {r.Error}";
    }

    private static AcceleratorProfile? LoadProfile()
    {
        try
        {
            return File.Exists(ProfilePath) ? JsonSerializer.Deserialize<AcceleratorProfile>(File.ReadAllText(ProfilePath)) : null;
        }
        catch
        {
            return null;
        }
    }

    private static void SaveProfile(AcceleratorProfile profile)
    {
        try
        {
            Directory.CreateDirectory(Logger.AppDirectory);
            string tmp = ProfilePath + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(profile, new JsonSerializerOptions { WriteIndented = true }));
            File.Move(tmp, ProfilePath, overwrite: true);
        }
        catch (Exception ex)
        {
            Logger.Warn($"Could not save accelerator profile: {ex.Message}");
        }
    }
}
