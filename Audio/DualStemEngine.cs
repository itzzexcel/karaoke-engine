using KaraokeEngine.Ai;
using KaraokeEngine.Utils;
using NAudio.CoreAudioApi;
using NAudio.Wave;
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;

namespace KaraokeEngine.Audio;

/// <summary>
/// One separated model output for a track (KARA_2 "karaoke" or Inst_HQ_3 "instrumental"),
/// filled chunk by chunk and cached on disk as a KRK1 file once complete.
/// </summary>
internal sealed class StemLane
{
    public required string Mode { get; init; } // karaoke | instrumental (model + cache key)
    public required short[] Pcm16 { get; init; }

    // 0 = pending, 1 = separating, 2 = AI ready
    public byte[] ChunkState { get; set; } = Array.Empty<byte>();
    public int ChunkFrames { get; set; } = 261120;
    public int StepFrames { get; set; } = 252300;
    public string ModelHash8 { get; set; } = "";
    public bool FromCache { get; set; }
    public bool SavedToCache { get; set; }

    public bool IsFullySeparated
    {
        get
        {
            byte[] st = ChunkState;
            if (st.Length == 0) return false;
            for (int i = 0; i < st.Length; i++)
            {
                if (st[i] != 2) return false;
            }
            return true;
        }
    }

    public int ReadyPct
    {
        get
        {
            byte[] st = ChunkState;
            if (st.Length == 0) return 0;
            int ready = 0;
            for (int i = 0; i < st.Length; i++)
            {
                if (st[i] == 2) ready++;
            }
            return (int)Math.Round(100.0 * ready / st.Length);
        }
    }

    /// <summary>True when the AI stem covers <paramref name="frame"/> (including the previous chunk's overlap tail).</summary>
    public bool IsReadyAt(int frame)
    {
        byte[] st = ChunkState;
        if (st.Length == 0) return false;
        int step = Math.Max(1, StepFrames);
        int idx = Math.Clamp(frame / step, 0, st.Length - 1);
        return st[idx] == 2 || (idx > 0 && st[idx - 1] == 2 && frame < (idx - 1) * step + ChunkFrames);
    }

    public static StemLane CreateEmpty(string mode, int sampleCount, int chunkFrames, int stepFrames, int totalFrames, string modelHash8)
        => new()
        {
            Mode = mode,
            Pcm16 = new short[sampleCount],
            ChunkFrames = chunkFrames,
            StepFrames = stepFrames,
            ChunkState = new byte[Math.Max(1, (int)Math.Ceiling(totalFrames / (double)stepFrames))],
            ModelHash8 = modelHash8,
        };

    public static StemLane CreateCached(string mode, short[] pcm16, int chunkFrames, int stepFrames, int totalFrames, string modelHash8)
    {
        byte[] allReady = new byte[Math.Max(1, (int)Math.Ceiling(totalFrames / (double)stepFrames))];
        Array.Fill(allReady, (byte)2);
        return new StemLane
        {
            Mode = mode,
            Pcm16 = pcm16,
            ChunkFrames = chunkFrames,
            StepFrames = stepFrames,
            ChunkState = allReady,
            ModelHash8 = modelHash8,
            FromCache = true,
            SavedToCache = true,
        };
    }
}

internal sealed class TrackBuffer
{
    public required string TrackId { get; init; }
    public required string Title { get; init; }
    public required short[] OriginalPcm16 { get; init; }
    public int TotalFrames => OriginalPcm16.Length / 2;

    /// <summary>KARA_2 output: instrumental + backing vocals (lead removed).</summary>
    public required StemLane Kara { get; init; }

    /// <summary>Inst_HQ_3 output: pure instrumental. Created lazily when the mixer needs it.</summary>
    public StemLane? Inst { get; set; }

    /// <summary>Set once the mixer needed the Inst lane for this track; the lane is then completed and cached.</summary>
    public bool InstRequested { get; set; }

    public bool FromCache => Kara.FromCache;
}

internal sealed record EngineStatusSnapshot(
    bool Enabled,
    string State,
    string Provider,
    string Mode,
    float VocalGain,
    StemGains StemGains,
    float MasterVolume,
    string TrackId,
    int SeparatedPct,
    bool InstRequested,
    int InstSeparatedPct,
    bool FromCache,
    int CacheEntries,
    double CacheMb,
    bool KaraokeModelInstalled,
    bool InstrumentalModelInstalled,
    float DownloadProgress,
    double LastChunkMs,
    string? Error
);

internal sealed class DualStemEngine : IWaveProvider, IDisposable
{
    private const float Inv32768 = 1f / 32768f;

    [DllImport("avrt.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr AvSetMmThreadCharacteristicsW(string taskName, ref uint taskIndex);

    [DllImport("avrt.dll", SetLastError = true)]
    private static extern bool AvRevertMmThreadCharacteristics(IntPtr avrtHandle);

    public const int ApiVersion = 2;
    private const string KaraMode = "karaoke";
    private const string InstMode = "instrumental";

    // One ONNX session per model so the lazy Inst_HQ_3 pass never evicts KARA_2 (and vice versa)
    private readonly OnnxStemSeparator _karaSep = new();
    private readonly OnnxStemSeparator _instSep = new();
    private DspVocalSuppressor _dsp = new(TidalStreamFetcher.TargetSampleRate);
    private readonly TidalStreamFetcher _fetcher = new();
    private readonly TidalSessionMuter _muter = new();
    private readonly StemDiskCache _cache = new();

    private readonly object _trackLock = new();

    private volatile TrackBuffer? _activeTrack;
    private TrackBuffer? _preloadedTrack;
    private CancellationTokenSource? _loadCts;
    private CancellationTokenSource? _preloadCts;
    private CancellationTokenSource? _disableStopCts;
    private Thread? _workerThread;
    private readonly CancellationTokenSource _shutdownCts = new();
    private readonly SemaphoreSlim _workerWake = new(0, 1);

    private WasapiOut? _wasapiOut;
    private WaveFormat _waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(
        TidalStreamFetcher.TargetSampleRate,
        TidalStreamFetcher.TargetChannels
    );
    private volatile int _outputSampleRate = TidalStreamFetcher.TargetSampleRate;
    private int _audioThreadId;
    private IntPtr _avrtHandle = IntPtr.Zero;

    // Runtime configuration / state
    private volatile bool _enabled;
    private volatile bool _playing;
    private volatile string _mode = "stems"; // stems | dsp
    private volatile bool _useGpu = true;
    private volatile bool _denoise = true; // UVR-style (f(x) - f(-x)) / 2: removes the model hiss floor, 2x inference
    private volatile float _targetLeadGain = 0.15f;
    private volatile float _targetBackingGain = 1.0f;
    private volatile float _targetInstGain = 1.0f;
    private float _smoothedLeadGain = 0.15f;
    private float _smoothedBackingGain = 1.0f;
    private float _smoothedInstGain = 1.0f;
    private volatile float _targetMasterVolume = 1.0f;
    private volatile float _smoothedMasterVolume = 1.0f;
    private volatile int _syncOffsetMs;

    // Live Tidal clock tracker for seamless zero-gap handoff after initial chunk separates
    private string _latestTidalTrackId = "";
    private double _latestTidalTimeSec;
    private DateTime _latestTidalTimeUtc = DateTime.UtcNow;
    private double _lastSyncTimeSec = -1.0;
    private int _largeDriftCount;

    // Audio thread playhead & smoothing (owned by WASAPI callback; cross-thread ops go via _audioCmdLock)
    private double _playFramePos;
    private double _rateMultiplier = 1.0;
    private double _filteredDriftSec = 0.0;
    private float _aiCrossfade = 0f;
    private float _instCrossfade = 0f;
    private float _seekFadeGain = 1f;
    private float _playFadeGain = 0f;
    private float _handoffGain = 1f;
    private volatile float _targetHandoffGain = 1f;
    private volatile float _handoffRampSec = 0.40f;
    private volatile bool _disablingFadeOut;
    private float _vocalDuckFramesRemaining;
    private bool _wasInAiMode;
    private DateTime _lastDisabledUtc = DateTime.UtcNow;
    private DateTime _lastStatusEmitUtc = DateTime.MinValue;
    private DateTime _resumeGraceUntilUtc = DateTime.MinValue;

    private readonly object _audioCmdLock = new();
    private volatile bool _hasPendingAudioCmd;
    private double _pendingSeekFrame = -1.0;
    private double _pendingPauseSnapFrame = -1.0;
    private bool _pendingSeekFade;
    private bool _pendingDspReset;
    private bool _pendingStartInAi;
    private bool _pendingHandoffFade;
    private float? _pendingHandoffStart;
    private float _pendingHandoffTarget = 1f;
    private float _pendingHandoffSec = 0.40f;
    private bool _pendingVocalDuckTransition;
    private bool _pendingCancelVocalDuck;

    // Progress / diagnostics
    private volatile string _state = "idle";
    private volatile string _loadingTrackId = "";
    private volatile int _loadingSeparatedPct;
    private volatile float _downloadProgress = -1f;
    private double _lastChunkMs;
    private string? _lastError;
    private readonly SemaphoreSlim _downloadLock = new(1, 1);
    private readonly Dictionary<string, DateTime> _lastDownloadAttemptUtc = new(StringComparer.OrdinalIgnoreCase);

    public WaveFormat WaveFormat => _waveFormat;

    public event Action? StatusChanged;

    public DualStemEngine()
    {
        _workerThread = new Thread(SeparationWorkerThreadMain)
        {
            IsBackground = true,
            Priority = ThreadPriority.BelowNormal,
            Name = "KaraokeSeparationWorker",
        };
        _workerThread.Start();
    }

    public EngineStatusSnapshot GetSnapshot()
    {
        var track = _activeTrack;

        int sepPct = 0;
        if (track != null && track.Kara.ChunkState.Length > 0)
        {
            sepPct = track.Kara.ReadyPct;
        }
        else if (!string.IsNullOrEmpty(_loadingTrackId))
        {
            sepPct = _loadingSeparatedPct;
        }

        StemLane? instLane = track?.Inst;
        bool instRequested = track != null && (track.InstRequested || (_mode != "dsp" && CurrentGains.NeedsInstrumentalStem));
        int instPct = instLane != null ? instLane.ReadyPct : 0;

        bool anySepLoaded = _karaSep.IsLoaded || _instSep.IsLoaded;
        string provider = _mode == "dsp"
            ? "DSP"
            : (track != null && track.FromCache && !anySepLoaded
                ? "Cached"
                : (_karaSep.IsLoaded ? _karaSep.ActiveProvider : (_instSep.IsLoaded ? _instSep.ActiveProvider : "DSP")));
        (int cacheEntries, double cacheMb) = _cache.GetStats();

        return new EngineStatusSnapshot(
            Enabled: _enabled,
            State: _state,
            Provider: provider,
            Mode: _mode,
            VocalGain: _targetLeadGain,
            StemGains: CurrentGains,
            MasterVolume: _targetMasterVolume,
            TrackId: track?.TrackId ?? _loadingTrackId,
            SeparatedPct: sepPct,
            InstRequested: instRequested,
            InstSeparatedPct: instPct,
            FromCache: track?.FromCache ?? false,
            CacheEntries: cacheEntries,
            CacheMb: cacheMb,
            KaraokeModelInstalled: ModelCatalog.IsModelInstalled("karaoke"),
            InstrumentalModelInstalled: ModelCatalog.IsModelInstalled("instrumental"),
            DownloadProgress: _downloadProgress,
            LastChunkMs: Math.Round(_lastChunkMs, 1),
            Error: _lastError
        );
    }

    private StemGains CurrentGains => new(_targetLeadGain, _targetBackingGain, _targetInstGain);

    /// <summary>Starts the smoothed stem gains at unity (original mix) so they melt toward the targets.</summary>
    private void ResetSmoothedGainsToUnity()
    {
        _smoothedLeadGain = 1.0f;
        _smoothedBackingGain = 1.0f;
        _smoothedInstGain = 1.0f;
    }

    private bool IsAiReadyAtFrame(TrackBuffer track, double frame)
        => _mode != "dsp" && track.Kara.IsReadyAt((int)Math.Max(0.0, frame));

    private void QueueAudioSeek(double targetFrame, bool fadeIn, bool resetDsp, bool startInAi = false)
    {
        lock (_audioCmdLock)
        {
            _pendingSeekFrame = targetFrame;
            _pendingPauseSnapFrame = -1.0;
            if (fadeIn) _pendingSeekFade = true;
            if (resetDsp) _pendingDspReset = true;
            if (startInAi) _pendingStartInAi = true;
            _hasPendingAudioCmd = true;
        }
    }

    private void QueueHandoffFade(float? startGain, float targetGain, float durationSec, bool vocalDuckMelt = false)
    {
        lock (_audioCmdLock)
        {
            _pendingHandoffFade = true;
            _pendingHandoffStart = startGain;
            _pendingHandoffTarget = targetGain;
            _pendingHandoffSec = MathF.Max(0.02f, durationSec);
            _targetHandoffGain = targetGain;
            _handoffRampSec = MathF.Max(0.02f, durationSec);
            if (vocalDuckMelt)
            {
                _pendingVocalDuckTransition = true;
                _pendingCancelVocalDuck = false;
            }
            _hasPendingAudioCmd = true;
        }
    }

    private void QueuePauseSnap(double targetFrame)
    {
        lock (_audioCmdLock)
        {
            if (_pendingSeekFrame < 0.0)
            {
                _pendingPauseSnapFrame = targetFrame;
                _hasPendingAudioCmd = true;
            }
        }
    }

    private void ClearPendingAudioCmds()
    {
        lock (_audioCmdLock)
        {
            _pendingSeekFrame = -1.0;
            _pendingPauseSnapFrame = -1.0;
            _pendingSeekFade = false;
            _pendingDspReset = false;
            _pendingStartInAi = false;
            _pendingHandoffFade = false;
            _pendingVocalDuckTransition = false;
            _pendingCancelVocalDuck = false;
            _hasPendingAudioCmd = false;
        }
    }

    private static float SoftLimit(float x)
    {
        float ax = MathF.Abs(x);
        if (ax <= 0.95f) return x;
        return MathF.CopySign(0.95f + 0.05f * MathF.Tanh((ax - 0.95f) * 20f), x);
    }

    private static float CubicSample(short[] pcm, int f0, int totalFrames, int ch, float t)
    {
        int fm1 = f0 > 0 ? f0 - 1 : 0;
        int fp1 = f0 + 1 < totalFrames ? f0 + 1 : totalFrames - 1;
        int fp2 = f0 + 2 < totalFrames ? f0 + 2 : totalFrames - 1;

        float y0 = pcm[fm1 * 2 + ch] * Inv32768;
        float y1 = pcm[f0 * 2 + ch] * Inv32768;
        float y2 = pcm[fp1 * 2 + ch] * Inv32768;
        float y3 = pcm[fp2 * 2 + ch] * Inv32768;

        float c0 = y1;
        float c1 = 0.5f * (y2 - y0);
        float c2 = y0 - 2.5f * y1 + 2f * y2 - 0.5f * y3;
        float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        return ((c3 * t + c2) * t + c1) * t + c0;
    }

    public void ClearCache()
    {
        _cache.ClearAll();
        lock (_trackLock)
        {
            foreach (var t in new[] { _activeTrack, _preloadedTrack })
            {
                if (t == null) continue;
                t.Kara.SavedToCache = false;
                if (t.Inst != null) t.Inst.SavedToCache = false;
            }
        }
        EmitStatus(force: true);
    }

    public void SetEnabled(bool enabled)
    {
        if (_enabled == enabled && !_disablingFadeOut) return;
        _enabled = enabled;
        _lastError = null;

        _disableStopCts?.Cancel();
        _disableStopCts?.Dispose();
        _disableStopCts = null;

        if (enabled)
        {
            bool wasFadingOut = _disablingFadeOut;
            _disablingFadeOut = false;

            var track = _activeTrack;
            if (track != null)
            {
                double liveSec = string.Equals(_latestTidalTrackId, track.TrackId, StringComparison.Ordinal)
                    ? (_latestTidalTimeSec + (_playing ? (DateTime.UtcNow - _latestTidalTimeUtc).TotalSeconds : 0.0))
                    : 0.0;
                double liveFrame = Math.Clamp((liveSec + _syncOffsetMs * 0.001) * TidalStreamFetcher.TargetSampleRate, 0.0, Math.Max(0, track.TotalFrames - 1));
                bool startInAi = IsAiReadyAtFrame(track, liveFrame);

                if (_wasapiOut != null && wasFadingOut)
                {
                    QueueHandoffFade(null, 1f, 0.65f, vocalDuckMelt: _playing);
                }
                else
                {
                    ClearPendingAudioCmds();
                    _playFramePos = liveFrame;
                    _rateMultiplier = 1.0;
                    _filteredDriftSec = 0.0;
                    _playFadeGain = 0f;
                    _seekFadeGain = 1f;
                    _handoffGain = 0f;
                    _targetHandoffGain = 1f;
                    _handoffRampSec = 0.65f;
                    _wasInAiMode = startInAi;
                    _aiCrossfade = startInAi ? 1f : 0f;
                    _instCrossfade = startInAi && track.Inst != null && track.Inst.IsReadyAt((int)liveFrame) ? 1f : 0f;
                    if (_playing)
                    {
                        ResetSmoothedGainsToUnity();
                        _vocalDuckFramesRemaining = 1.15f * _outputSampleRate;
                    }
                    EnsureOutputStarted();
                }

                if (_playing) _muter.FadeToAsync(0f, 650);
                else _muter.SetMuted(true);
            }
            WakeWorker();
            UpdateState();
        }
        else
        {
            _lastDisabledUtc = DateTime.UtcNow;
            if (_wasapiOut != null && _playing && _activeTrack != null)
            {
                _disablingFadeOut = true;
                QueueHandoffFade(null, 0f, 0.32f, vocalDuckMelt: false);
                _muter.FadeToAsync(1.0f, 320);

                var cts = new CancellationTokenSource();
                _disableStopCts = cts;
                CancellationToken ct = cts.Token;
                _ = Task.Run(async () =>
                {
                    try
                    {
                        await Task.Delay(360, ct).ConfigureAwait(false);
                        if (_enabled || ct.IsCancellationRequested) return;
                        _disablingFadeOut = false;
                        _muter.EnsureUnmuted();
                        StopOutput();
                        _state = "idle";
                        EmitStatus(force: true);
                    }
                    catch (OperationCanceledException) { }
                });
            }
            else
            {
                _disablingFadeOut = false;
                _muter.EnsureUnmuted();
                StopOutput();
                _state = "idle";
            }
        }

        EmitStatus(force: true);
    }

    public void UpdateConfig(
        float? vocalGain,
        float? masterVolume,
        string? mode,
        bool? useGpu,
        int? syncOffsetMs,
        int? cacheMaxMb = null,
        StemGains? stemGains = null,
        bool? denoise = null)
    {
        bool modeChanged = false;
        bool gainsChanged = false;
        string? norm = string.IsNullOrWhiteSpace(mode) ? null : mode.Trim().ToLowerInvariant();

        if (stemGains.HasValue)
        {
            var g = stemGains.Value.Clamped();
            gainsChanged = g != CurrentGains;
            _targetLeadGain = g.Lead;
            _targetBackingGain = g.Backing;
            _targetInstGain = g.Instrumental;
        }
        else if (vocalGain.HasValue || norm is "karaoke" or "instrumental")
        {
            // Legacy clients (plugin < stems): map { mode, vocalGain } onto the 3-stem mixer
            float vg = Math.Clamp(vocalGain ?? _targetLeadGain, 0f, 1f);
            var prev = CurrentGains;
            _targetLeadGain = vg;
            if (norm == "karaoke")
            {
                _targetBackingGain = 1f;
                _targetInstGain = 1f;
            }
            else if (norm == "instrumental")
            {
                _targetBackingGain = vg;
                _targetInstGain = 1f;
            }
            gainsChanged = prev != CurrentGains;
        }

        if (gainsChanged)
        {
            lock (_audioCmdLock)
            {
                _pendingCancelVocalDuck = true;
                _hasPendingAudioCmd = true;
            }
        }

        if (masterVolume.HasValue)
            _targetMasterVolume = Math.Clamp(masterVolume.Value, 0f, 1f);

        if (cacheMaxMb.HasValue)
            _cache.SetMaxSizeMb(cacheMaxMb.Value);

        if (norm != null)
        {
            string nextMode = norm == "dsp" ? "dsp" : (norm is "stems" or "karaoke" or "instrumental" ? "stems" : _mode);
            if (nextMode != _mode)
            {
                _mode = nextMode;
                modeChanged = true;
            }
        }

        // Denoise changes the lane cache key, so lanes re-separate (or reload the matching cache) on their own
        if (denoise.HasValue && denoise.Value != _denoise)
        {
            _denoise = denoise.Value;
            gainsChanged = true; // wake the worker
        }

        // GPU toggles are picked up lazily: each separator reloads on its next EnsureLoadedAsync(useGpu)
        if (useGpu.HasValue)
            _useGpu = useGpu.Value;

        if (syncOffsetMs.HasValue)
            _syncOffsetMs = Math.Clamp(syncOffsetMs.Value, -500, 500);

        if (modeChanged || gainsChanged)
        {
            if (modeChanged && _enabled && _wasapiOut != null)
            {
                // stems <-> dsp: lanes stay valid, just dip briefly to hide the path switch
                QueueHandoffFade(0.35f, 1f, 0.16f);
            }
            WakeWorker();
        }

        UpdateState();
        EmitStatus(force: true);
    }

    public void HandleSeek(string? trackId, double targetTimeSec, bool playing)
    {
        _playing = playing;
        if (!string.IsNullOrEmpty(trackId))
        {
            _latestTidalTrackId = trackId;
        }
        _latestTidalTimeSec = targetTimeSec;
        _latestTidalTimeUtc = DateTime.UtcNow;
        _lastSyncTimeSec = targetTimeSec;
        _largeDriftCount = 0;

        if (!_enabled) return;

        var track = _activeTrack;
        if (track == null) return;
        if (!string.IsNullOrEmpty(trackId) && track.TrackId != trackId) return;

        double targetSec = Math.Max(0.0, targetTimeSec + (_syncOffsetMs * 0.001));
        double targetFrame = Math.Clamp(targetSec * TidalStreamFetcher.TargetSampleRate, 0.0, Math.Max(0, track.TotalFrames - 1));
        _rateMultiplier = 1.0;
        _filteredDriftSec = 0.0;
        QueueAudioSeek(targetFrame, fadeIn: true, resetDsp: true);
        WakeWorker();
    }

    public void HandleSync(string? trackId, double currentTimeSec, bool playing, float? masterVolume)
    {
        bool wasPlaying = _playing;
        if (masterVolume.HasValue)
            _targetMasterVolume = Math.Clamp(masterVolume.Value, 0f, 1f);

        if (!string.IsNullOrEmpty(trackId))
        {
            _latestTidalTrackId = trackId;
        }
        _latestTidalTimeSec = currentTimeSec;
        _latestTidalTimeUtc = DateTime.UtcNow;

        if (!_enabled)
        {
            _playing = playing;
            return;
        }

        var track = _activeTrack;
        if (track == null)
        {
            _playing = playing;
            return;
        }
        if (!string.IsNullOrEmpty(trackId) && track.TrackId != trackId)
        {
            _playing = playing;
            return;
        }

        double targetSec = Math.Max(0.0, currentTimeSec + (_syncOffsetMs * 0.001));
        double targetFrame = Math.Clamp(targetSec * TidalStreamFetcher.TargetSampleRate, 0.0, Math.Max(0, track.TotalFrames - 1));

        if (!playing)
        {
            _playing = false;
            _rateMultiplier = 1.0;
            _filteredDriftSec = 0.0;
            _largeDriftCount = 0;
            double curPos = Volatile.Read(ref _playFramePos);
            // Snap playhead silently once pause fade reaches 0f so resume starts at the exact Tidal pause timestamp
            if (Math.Abs(targetFrame - curPos) > 0.04 * TidalStreamFetcher.TargetSampleRate)
            {
                QueuePauseSnap(targetFrame);
            }
            if (wasPlaying)
            {
                Logger.Info($"[TRANSPORT] Paused @ {curPos / TidalStreamFetcher.TargetSampleRate:F2}s (tidal={currentTimeSec:F2}s)");
            }
            return;
        }

        if (!wasPlaying)
        {
            _rateMultiplier = 1.0;
            _filteredDriftSec = 0.0;
            _largeDriftCount = 0;
            _lastSyncTimeSec = currentTimeSec;
            _resumeGraceUntilUtc = DateTime.UtcNow.AddMilliseconds(1200);
            _muter.ForceMuteBurstAsync();

            double curPos = Volatile.Read(ref _playFramePos);
            double resumeDriftSec = (targetFrame - curPos) / TidalStreamFetcher.TargetSampleRate;
            Logger.Info($"[TRANSPORT] Resumed @ {curPos / TidalStreamFetcher.TargetSampleRate:F2}s (tidal={currentTimeSec:F2}s, drift={resumeDriftSec:F3}s)");
            if (Math.Abs(resumeDriftSec) > 0.04)
            {
                bool startInAi = IsAiReadyAtFrame(track, targetFrame);
                QueueAudioSeek(targetFrame, fadeIn: true, resetDsp: !startInAi, startInAi: startInAi);
            }
            _playing = true;
            WakeWorker();
            return;
        }

        _playing = true;

        _muter.EnforceIfMutedAsync();
        if (DateTime.UtcNow < _resumeGraceUntilUtc)
        {
            _rateMultiplier = 1.0;
            _filteredDriftSec = 0.0;
            _largeDriftCount = 0;
            return;
        }

        // Ignore duplicate staircase currentTimeSec samples from Tidal IPC so we never compute artificial negative drift
        if (Math.Abs(currentTimeSec - _lastSyncTimeSec) < 0.001)
        {
            return;
        }
        _lastSyncTimeSec = currentTimeSec;

        double driftSec = (targetFrame - Volatile.Read(ref _playFramePos)) / TidalStreamFetcher.TargetSampleRate;
        _filteredDriftSec = _filteredDriftSec * 0.65 + driftSec * 0.35;

        // Require 3 consecutive fresh sync ticks > 2.0s desync before hard snapping (explicit seeks already use HandleSeek)
        if (Math.Abs(driftSec) > 2.0)
        {
            _largeDriftCount++;
            if (_largeDriftCount >= 3)
            {
                _largeDriftCount = 0;
                _rateMultiplier = 1.0;
                _filteredDriftSec = 0.0;
                Logger.Info($"[SYNC-SNAP] Large sustained desync ({driftSec:F3}s) -> snapping to {targetSec:F2}s");
                QueueAudioSeek(targetFrame, fadeIn: true, resetDsp: true);
                WakeWorker();
            }
        }
        else
        {
            _largeDriftCount = 0;
            if (Math.Abs(_filteredDriftSec) >= 0.14)
            {
                double nudge = Math.Clamp(_filteredDriftSec * 0.012, -0.0018, 0.0018);
                _rateMultiplier = 1.0 + nudge;
            }
            else
            {
                _rateMultiplier = 1.0;
            }
        }
    }

    public void LoadTrack(
        string trackId,
        string title,
        string manifestMimeType,
        string[] urls,
        string? encryptionType,
        string? keyId,
        double startTimeSec,
        bool playing,
        bool preload)
    {
        if (preload)
        {
            lock (_trackLock)
            {
                if (_activeTrack?.TrackId == trackId || _preloadedTrack?.TrackId == trackId)
                    return;
            }
            _preloadCts?.Cancel();
            _preloadCts?.Dispose();
            _preloadCts = new CancellationTokenSource();
            var pct = _preloadCts.Token;
            _ = Task.Run(() => FetchAndPrepareTrackAsync(trackId, title, manifestMimeType, urls, encryptionType, keyId, 0, playing, isPreload: true, preloadedPartial: null, pct), pct);
            return;
        }

        _playing = playing;
        _latestTidalTrackId = trackId;
        _latestTidalTimeSec = startTimeSec;
        _latestTidalTimeUtc = DateTime.UtcNow;
        _lastSyncTimeSec = startTimeSec;
        _largeDriftCount = 0;

        if (_loadingTrackId == trackId)
        {
            return;
        }

        // Fast promote preloaded track ONLY if AI is 100% separated (or track is from cache / DSP mode)
        TrackBuffer? promoted = null;
        TrackBuffer? preloadedOrig = null;
        lock (_trackLock)
        {
            if (_activeTrack?.TrackId == trackId)
            {
                HandleSync(trackId, startTimeSec, playing, null);
                return;
            }
            if (_preloadedTrack?.TrackId == trackId)
            {
                var candidate = _preloadedTrack;
                _preloadedTrack = null;
                bool fullyReady = _mode == "dsp" || IsTrackReadyForGains(candidate);
                if (fullyReady)
                {
                    promoted = candidate;
                    double promotedFrame = Math.Clamp((startTimeSec + _syncOffsetMs * 0.001) * TidalStreamFetcher.TargetSampleRate, 0.0, Math.Max(0, promoted.TotalFrames - 1));
                    bool startInAi = IsAiReadyAtFrame(promoted, promotedFrame);

                    _rateMultiplier = 1.0;
                    _filteredDriftSec = 0.0;
                    if (_wasapiOut != null)
                    {
                        _activeTrack = promoted;
                        QueueAudioSeek(promotedFrame, fadeIn: true, resetDsp: !startInAi, startInAi: startInAi);
                    }
                    else
                    {
                        ClearPendingAudioCmds();
                        _playFramePos = promotedFrame;
                        _seekFadeGain = 0f;
                        _wasInAiMode = startInAi;
                        _aiCrossfade = startInAi ? 1f : 0f;
                        _instCrossfade = startInAi && promoted.Inst != null && promoted.Inst.IsReadyAt((int)promotedFrame) ? 1f : 0f;
                        _dsp.Reset();
                        _activeTrack = promoted;
                    }
                }
                else
                {
                    preloadedOrig = candidate;
                }
            }
        }

        if (promoted != null)
        {
            Logger.Info($"Promoted 100% ready preloaded track '{title}' ({trackId}) cleanly.");
            if (_enabled)
            {
                if (_wasapiOut != null)
                {
                    QueueHandoffFade(0f, 1f, 0.08f, vocalDuckMelt: false);
                }
                else
                {
                    _handoffGain = 0f;
                    _targetHandoffGain = 1f;
                    _handoffRampSec = 0.08f;
                    EnsureOutputStarted();
                }
                if (_muter.IsMuted)
                {
                    _muter.SetMuted(true);
                    if (playing) _muter.ForceMuteBurstAsync();
                }
                else if (playing)
                {
                    _muter.FadeToAsync(0f, 120);
                }
                else
                {
                    _muter.SetMuted(true);
                }
            }
            WakeWorker();
            UpdateState();
            EmitStatus(force: true);
            return;
        }

        _loadCts?.Cancel();
        _loadCts?.Dispose();
        _loadCts = new CancellationTokenSource();
        var ct = _loadCts.Token;

        _loadingTrackId = trackId;
        _loadingSeparatedPct = 0;
        _lastError = null;
        bool hasInstantStemCache = _mode == "dsp"
            ? _cache.HasOriginal(trackId)
            : (_cache.HasOriginal(trackId) &&
               HasCachedLane(trackId, KaraMode) &&
               (!CurrentGains.NeedsInstrumentalStem || HasCachedLane(trackId, InstMode)));

        if (!hasInstantStemCache)
        {
            _state = "loading";
            // Silence previous track in karaoke-engine and unmute TIDALPlayer immediately so the user hears the new song at 0.00s while we prepare!
            lock (_trackLock)
            {
                _activeTrack = null;
            }
            if (_enabled)
            {
                QueueHandoffFade(0f, 0f, 0.02f);
                _muter.EnsureUnmuted();
            }
        }
        else if (_enabled)
        {
            // Both original and AI stem are already cached on disk (~20ms load); keep TIDALPlayer muted for zero-flicker transition
            _muter.SetMuted(true);
        }
        EmitStatus(force: true);

        _ = Task.Run(() => FetchAndPrepareTrackAsync(trackId, title, manifestMimeType, urls, encryptionType, keyId, startTimeSec, playing, isPreload: false, preloadedOrig, ct), ct);
    }

    private async Task FetchAndPrepareTrackAsync(
        string trackId,
        string title,
        string manifestMimeType,
        string[] urls,
        string? encryptionType,
        string? keyId,
        double startTimeSec,
        bool playing,
        bool isPreload,
        TrackBuffer? preloadedPartial,
        CancellationToken ct)
    {
        try
        {
            if (isPreload)
            {
                await Task.Yield();
            }

            short[]? origPcm16 = preloadedPartial?.OriginalPcm16 ?? _cache.TryLoadOriginal(trackId);
            if (origPcm16 != null)
            {
                Logger.Info($"Cache HIT original '{title}' ({trackId}) in memory-ready PCM16.");
            }
            else
            {
                origPcm16 = await _fetcher.FetchAndDecode44kStereoPcm16Async(manifestMimeType, urls, encryptionType, keyId, ct);
                ct.ThrowIfCancellationRequested();
                _cache.SaveOriginalBackground(trackId, origPcm16);
            }

            bool stems = _mode != "dsp";
            int totalFrames = origPcm16.Length / 2;
            var (karaChunk, karaStep) = LayoutFor(_karaSep);
            var (instChunk, instStep) = LayoutFor(_instSep);

            StemLane? partialKara = preloadedPartial?.Kara is { } pk && pk.Pcm16.Length == origPcm16.Length ? pk : null;
            StemLane? partialInst = preloadedPartial?.Inst is { } pi && pi.Pcm16.Length == origPcm16.Length ? pi : null;

            StemLane kara = (partialKara?.IsFullySeparated == true ? partialKara : null)
                ?? TryLoadCachedLane(trackId, KaraMode, origPcm16, karaChunk, karaStep)
                ?? partialKara
                ?? StemLane.CreateEmpty(KaraMode, origPcm16.Length, karaChunk, karaStep, totalFrames, "");
            StemLane? inst = (partialInst?.IsFullySeparated == true ? partialInst : null)
                ?? TryLoadCachedLane(trackId, InstMode, origPcm16, instChunk, instStep)
                ?? partialInst;

            if (kara.FromCache) Logger.Info($"Cache HIT karaoke stem '{title}' (#{kara.ModelHash8}) -> instant AI ready!");
            if (inst?.FromCache == true) Logger.Info($"Cache HIT instrumental stem '{title}' (#{inst.ModelHash8}).");

            var track = new TrackBuffer
            {
                TrackId = trackId,
                Title = title,
                OriginalPcm16 = origPcm16,
                Kara = kara,
                Inst = inst,
                InstRequested = (preloadedPartial?.InstRequested ?? false) || (stems && CurrentGains.NeedsInstrumentalStem),
            };

            // Pre-separate the ENTIRE track in background while TIDALPlayer plays cleanly so karaoke-engine
            // never runs heavy GPU inference on the first seconds of output audio.
            if (!isPreload && _enabled && stems)
            {
                bool karaOk = await PreSeparateLaneAsync(track, KaraMode, startTimeSec, ct);
                if (karaOk && track.InstRequested)
                {
                    await PreSeparateLaneAsync(track, InstMode, startTimeSec, ct);
                }
            }

            if (isPreload)
            {
                lock (_trackLock)
                {
                    _preloadedTrack = track;
                }
                WakeWorker();
                return;
            }

            double finalStartSec = string.Equals(_latestTidalTrackId, trackId, StringComparison.Ordinal)
                ? (_latestTidalTimeSec + (_playing ? (DateTime.UtcNow - _latestTidalTimeUtc).TotalSeconds : 0.0))
                : startTimeSec;

            double startFrameClamped = Math.Clamp((finalStartSec + _syncOffsetMs * 0.001) * TidalStreamFetcher.TargetSampleRate, 0.0, Math.Max(0, track.TotalFrames - 1));
            bool startInAi = IsAiReadyAtFrame(track, startFrameClamped);
            bool startInstReady = startInAi && track.Inst != null && track.Inst.IsReadyAt((int)startFrameClamped);
            bool needGradualCrossfade = (!track.FromCache || !_muter.IsMuted) && _playing && _enabled;
            float fadeSec = needGradualCrossfade ? 0.65f : 0.06f;

            lock (_trackLock)
            {
                _rateMultiplier = 1.0;
                _filteredDriftSec = 0.0;
                if (_wasapiOut != null)
                {
                    _activeTrack = track;
                    QueueAudioSeek(startFrameClamped, fadeIn: true, resetDsp: !startInAi, startInAi: startInAi);
                    QueueHandoffFade(0f, 1f, fadeSec, vocalDuckMelt: needGradualCrossfade);
                }
                else
                {
                    ClearPendingAudioCmds();
                    _playFramePos = startFrameClamped;
                    _seekFadeGain = 0f;
                    _handoffGain = 0f;
                    _targetHandoffGain = 1f;
                    _handoffRampSec = fadeSec;
                    if (needGradualCrossfade)
                    {
                        ResetSmoothedGainsToUnity();
                        _vocalDuckFramesRemaining = 1.15f * _outputSampleRate;
                    }
                    _wasInAiMode = startInAi;
                    _aiCrossfade = startInAi ? 1f : 0f;
                    _instCrossfade = startInstReady ? 1f : 0f;
                    _dsp.Reset();
                    _activeTrack = track;
                }
            }

            _loadingTrackId = "";
            _loadingSeparatedPct = 0;
            if (_enabled)
            {
                EnsureOutputStarted();
                if (needGradualCrossfade)
                {
                    _muter.FadeToAsync(0f, 650);
                }
                else
                {
                    _muter.SetMuted(true);
                    if (_playing) _muter.ForceMuteBurstAsync();
                }
            }
            WakeWorker();
            UpdateState();
            EmitStatus(force: true);
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            if (!isPreload)
            {
                _loadingTrackId = "";
                _loadingSeparatedPct = 0;
                _lastError = ex.Message;
                _state = "error";
                _muter.EnsureUnmuted();
                Logger.Error($"LoadTrack failed ({trackId}): {ex.Message}");
                EmitStatus(force: true);
            }
        }
    }

    /// <summary>
    /// Separates every chunk of one lane (playhead-outward) before the track is handed to the audio thread.
    /// Returns false when the model is unavailable or keeps failing.
    /// </summary>
    private async Task<bool> PreSeparateLaneAsync(TrackBuffer track, string laneMode, double startTimeSec, CancellationToken ct)
    {
        var sep = SeparatorFor(laneMode);
        if (!ModelCatalog.IsModelInstalled(laneMode))
        {
            await StartModelDownloadAsync(laneMode);
        }
        if (!ModelCatalog.IsModelInstalled(laneMode)) return false;
        if (!await sep.EnsureLoadedAsync(laneMode, _useGpu, ct, _denoise).ConfigureAwait(false)) return false;

        var (chunkFrames, stepFrames) = LayoutFor(sep);
        string hash8 = LaneHash(sep.LoadedModelHash8);
        StemLane lane;
        lock (_trackLock)
        {
            lane = laneMode == InstMode ? GetOrCreateInstLane(track, chunkFrames, stepFrames, hash8) : track.Kara;
            EnsureLaneLayout(lane, track.TotalFrames, chunkFrames, stepFrames, hash8);
        }
        if (lane.IsFullySeparated)
        {
            SaveLaneIfComplete(track, lane);
            return true;
        }

        short[] scratch = Array.Empty<short>();
        int failures = 0;
        var sepSw = Stopwatch.StartNew();
        while (true)
        {
            ct.ThrowIfCancellationRequested();
            double curTidalSec = string.Equals(_latestTidalTrackId, track.TrackId, StringComparison.Ordinal)
                ? (_latestTidalTimeSec + (_playing ? (DateTime.UtcNow - _latestTidalTimeUtc).TotalSeconds : 0.0))
                : startTimeSec;
            int liveChunk = Math.Clamp((int)(Math.Max(0.0, curTidalSec) * TidalStreamFetcher.TargetSampleRate / Math.Max(1, lane.StepFrames)), 0, Math.Max(0, lane.ChunkState.Length - 1));

            int idx;
            lock (_trackLock)
            {
                idx = ClaimNextChunk(track, lane, liveChunk);
            }
            if (idx < 0)
            {
                if (lane.IsFullySeparated) break;
                return false; // remaining chunks are blocked (e.g. Kara lane incomplete)
            }

            if (!SeparateLaneChunk(sep, track, lane, idx, ref scratch) && ++failures > 3)
            {
                return false;
            }

            _loadingSeparatedPct = CombinedReadyPct(track);
            EmitStatus(force: false);

            // Yield a 10ms breather between chunks so Windows DWM/Tidal audio thread never experiences GPU scheduling jitter
            await Task.Delay(10, ct).ConfigureAwait(false);
        }

        sepSw.Stop();
        lane.FromCache = true;
        SaveLaneIfComplete(track, lane);
        Logger.Info($"Prepared 100% of '{track.Title}' [{laneMode}] ({lane.ChunkState.Length} chunks in {sepSw.Elapsed.TotalSeconds:F2}s).");
        return true;
    }

    public async Task StartModelDownloadAsync(string mode)
    {
        if (!await _downloadLock.WaitAsync(0)) return;
        try
        {
            _lastError = null;
            await ModelCatalog.DownloadModelAsync(mode, progress =>
            {
                _downloadProgress = progress;
                EmitStatus(force: false);
            }, _shutdownCts.Token);

            _downloadProgress = -1f;
            WakeWorker();
            UpdateState();
            EmitStatus(force: true);
        }
        catch (Exception ex)
        {
            _downloadProgress = -1f;
            _lastError = $"Model download failed: {ex.Message}";
            Logger.Error(_lastError);
            EmitStatus(force: true);
        }
        finally
        {
            _downloadLock.Release();
        }
    }

    private OnnxStemSeparator SeparatorFor(string laneMode) => laneMode == InstMode ? _instSep : _karaSep;

    /// <summary>Lane/cache identity: model hash plus a "dn" suffix for denoised output, so noisy and denoised stems never mix.</summary>
    private string LaneHash(string modelHash8)
        => string.IsNullOrEmpty(modelHash8) || modelHash8 == "none" || !_denoise ? modelHash8 : modelHash8 + "dn";

    private static (int ChunkFrames, int StepFrames) LayoutFor(OnnxStemSeparator sep)
    {
        int chunkFrames = sep.IsLoaded ? sep.GetExactChunkFrames() : 261120;
        return (chunkFrames, Math.Max(1024, chunkFrames - 8820));
    }

    private bool HasCachedLane(string trackId, string laneMode)
    {
        if (!ModelCatalog.IsModelInstalled(laneMode)) return false;
        string hash8 = ModelCatalog.GetModelHash8(laneMode);
        return hash8 != "none" && _cache.HasInstrumental(trackId, laneMode, LaneHash(hash8));
    }

    private StemLane? TryLoadCachedLane(string trackId, string laneMode, short[] orig, int chunkFrames, int stepFrames)
    {
        if (!ModelCatalog.IsModelInstalled(laneMode)) return null;
        string hash8 = ModelCatalog.GetModelHash8(laneMode);
        if (hash8 == "none") return null;
        hash8 = LaneHash(hash8);
        short[]? pcm = _cache.TryLoadInstrumental(trackId, laneMode, hash8);
        if (pcm == null || pcm.Length != orig.Length) return null;
        return StemLane.CreateCached(laneMode, pcm, chunkFrames, stepFrames, orig.Length / 2, hash8);
    }

    /// <summary>Kara lane complete and, when the current gains (or an earlier request) need it, the Inst lane complete too.</summary>
    private bool IsTrackReadyForGains(TrackBuffer track)
        => track.Kara.IsFullySeparated &&
           (!(track.InstRequested || CurrentGains.NeedsInstrumentalStem) || (track.Inst?.IsFullySeparated ?? false));

    private static int CombinedReadyPct(TrackBuffer track)
        => track.InstRequested
            ? (track.Kara.ReadyPct + (track.Inst?.ReadyPct ?? 0)) / 2
            : track.Kara.ReadyPct;

    // Must hold _trackLock
    private static StemLane GetOrCreateInstLane(TrackBuffer track, int chunkFrames, int stepFrames, string hash8)
    {
        track.Inst ??= StemLane.CreateEmpty(InstMode, track.OriginalPcm16.Length, chunkFrames, stepFrames, track.TotalFrames, hash8);
        return track.Inst;
    }

    // Must hold _trackLock
    private static void EnsureLaneLayout(StemLane lane, int totalFrames, int chunkFrames, int stepFrames, string modelHash8)
    {
        if (lane.FromCache && lane.IsFullySeparated &&
            (string.IsNullOrEmpty(lane.ModelHash8) || string.IsNullOrEmpty(modelHash8) || lane.ModelHash8 == modelHash8))
        {
            return;
        }

        int expectedChunks = Math.Max(1, (int)Math.Ceiling(totalFrames / (double)stepFrames));
        bool hashChanged = !string.IsNullOrEmpty(lane.ModelHash8) && !string.IsNullOrEmpty(modelHash8) && lane.ModelHash8 != modelHash8;
        if (lane.ChunkFrames != chunkFrames ||
            lane.StepFrames != stepFrames ||
            lane.ChunkState.Length != expectedChunks ||
            hashChanged)
        {
            lane.ChunkFrames = chunkFrames;
            lane.StepFrames = stepFrames;
            lane.ChunkState = new byte[expectedChunks];
            lane.FromCache = false;
            lane.SavedToCache = false;
            lane.ModelHash8 = modelHash8;
        }
        else if (string.IsNullOrEmpty(lane.ModelHash8))
        {
            lane.ModelHash8 = modelHash8;
        }
    }

    /// <summary>
    /// Claims (marks 1) the next pending chunk searching outward from <paramref name="startChunk"/>.
    /// Inst chunks are only claimed once the Kara lane covers the same span, so Backing = K - I is never half-baked.
    /// Must hold _trackLock.
    /// </summary>
    private static int ClaimNextChunk(TrackBuffer track, StemLane lane, int startChunk)
    {
        byte[] st = lane.ChunkState;
        int n = st.Length;
        bool gateOnKara = !ReferenceEquals(lane, track.Kara);
        for (int offset = 0; offset < n; offset++)
        {
            int c = (startChunk + offset) % n;
            if (st[c] != 0) continue;
            if (gateOnKara)
            {
                int s = c * lane.StepFrames;
                int e = Math.Max(s, Math.Min(track.TotalFrames - 1, s + lane.ChunkFrames - 1));
                if (!track.Kara.IsReadyAt(s) || !track.Kara.IsReadyAt(e)) continue;
            }
            st[c] = 1;
            return c;
        }
        return -1;
    }

    /// <summary>Runs one claimed chunk through the lane's model and crossfades it into the previous chunk's overlap tail.</summary>
    private bool SeparateLaneChunk(OnnxStemSeparator sep, TrackBuffer track, StemLane lane, int chunkIdx, ref short[] scratch)
    {
        byte[] states = lane.ChunkState; // captured: a layout reset swaps the array and orphans this result
        bool denoise = _denoise;
        if (denoise != lane.ModelHash8.EndsWith("dn", StringComparison.Ordinal) && !string.IsNullOrEmpty(lane.ModelHash8))
        {
            states[chunkIdx] = 0; // denoise toggled since the layout was set; next EnsureLaneLayout resets the lane
            return false;
        }
        int chunkFrames = lane.ChunkFrames;
        int startFrame = chunkIdx * lane.StepFrames;
        int validFrames = Math.Min(chunkFrames, Math.Max(0, track.TotalFrames - startFrame));
        if (validFrames <= 0)
        {
            states[chunkIdx] = 2;
            return true;
        }
        if (scratch.Length < chunkFrames * 2)
        {
            scratch = new short[chunkFrames * 2];
        }

        var sw = Stopwatch.StartNew();
        bool ok = sep.SeparateChunk(
            track.OriginalPcm16.AsSpan(startFrame * 2, validFrames * 2),
            validFrames,
            scratch.AsSpan(0, validFrames * 2),
            denoise
        );
        sw.Stop();
        _lastChunkMs = sw.Elapsed.TotalMilliseconds;

        if (!ReferenceEquals(states, lane.ChunkState)) return false;
        if (!ok)
        {
            states[chunkIdx] = 0;
            return false;
        }

        int overlapFrames = Math.Min(8820, validFrames);
        bool blendLeftEdge = chunkIdx > 0 && states[chunkIdx - 1] == 2 && overlapFrames > 0;
        short[] dest = lane.Pcm16;
        if (blendLeftEdge)
        {
            for (int f = 0; f < overlapFrames; f++)
            {
                float alpha = f / (float)overlapFrames;
                float inv = 1f - alpha;
                int idx = (startFrame + f) * 2;
                dest[idx] = (short)Math.Clamp((int)MathF.Round(dest[idx] * inv + scratch[f * 2] * alpha), -32768, 32767);
                dest[idx + 1] = (short)Math.Clamp((int)MathF.Round(dest[idx + 1] * inv + scratch[f * 2 + 1] * alpha), -32768, 32767);
            }
            Array.Copy(scratch, overlapFrames * 2, dest, (startFrame + overlapFrames) * 2, (validFrames - overlapFrames) * 2);
        }
        else
        {
            Array.Copy(scratch, 0, dest, startFrame * 2, validFrames * 2);
        }

        states[chunkIdx] = 2;
        return true;
    }

    private void SaveLaneIfComplete(TrackBuffer track, StemLane lane)
    {
        if (lane.SavedToCache || !lane.IsFullySeparated) return;
        lane.SavedToCache = true;
        string hash8 = string.IsNullOrEmpty(lane.ModelHash8) ? LaneHash(SeparatorFor(lane.Mode).LoadedModelHash8) : lane.ModelHash8;
        _cache.SaveInstrumentalBackground(track.TrackId, lane.Mode, hash8, lane.Pcm16);
    }

    /// <summary>Loads the lane's ONNX model; kicks off a background download (30 s backoff) when it is missing.</summary>
    private bool EnsureSeparatorReady(OnnxStemSeparator sep, string laneMode, CancellationToken ct)
    {
        if (ModelCatalog.IsModelInstalled(laneMode))
        {
            return sep.EnsureLoadedAsync(laneMode, _useGpu, ct, _denoise).GetAwaiter().GetResult();
        }

        lock (_lastDownloadAttemptUtc)
        {
            if (_lastDownloadAttemptUtc.TryGetValue(laneMode, out var last) && (DateTime.UtcNow - last).TotalSeconds < 30)
                return false;
            _lastDownloadAttemptUtc[laneMode] = DateTime.UtcNow;
        }
        _ = StartModelDownloadAsync(laneMode);
        return false;
    }

    private void SeparationWorkerThreadMain()
    {
        CancellationToken ct = _shutdownCts.Token;
        short[] chunkOutScratch = Array.Empty<short>();

        while (!ct.IsCancellationRequested)
        {
            try
            {
                if (!_enabled && (_karaSep.IsLoaded || _instSep.IsLoaded) && (DateTime.UtcNow - _lastDisabledUtc).TotalSeconds > 600)
                {
                    if (_karaSep.IsLoaded) _karaSep.Unload();
                    if (_instSep.IsLoaded) _instSep.Unload();
                    EmitStatus(force: true);
                }

                if (!_enabled || _mode == "dsp")
                {
                    _workerWake.Wait(1500, ct);
                    continue;
                }

                bool needInst = CurrentGains.NeedsInstrumentalStem;
                TrackBuffer? activeSnap;
                TrackBuffer? preloadSnap;
                lock (_trackLock)
                {
                    activeSnap = _activeTrack;
                    preloadSnap = _preloadedTrack;
                    if (needInst)
                    {
                        // Lazy second pass: once a track needs Inst_HQ_3 it is completed and cached
                        if (activeSnap != null) activeSnap.InstRequested = true;
                        if (preloadSnap != null) preloadSnap.InstRequested = true;
                    }
                }

                bool didWork = false;
                bool blocked = false;
                bool workedOnActive = false;

                // Priority: active Kara -> active Inst -> preload Kara -> preload Inst
                var plan = new (TrackBuffer? Track, string LaneMode, bool IsActive)[]
                {
                    (activeSnap, KaraMode, true),
                    (activeSnap, InstMode, true),
                    (preloadSnap, KaraMode, false),
                    (preloadSnap, InstMode, false),
                };

                foreach (var (track, laneMode, isActive) in plan)
                {
                    if (track == null) continue;
                    bool isInst = laneMode == InstMode;
                    if (isInst && (!track.InstRequested || Array.IndexOf(track.Kara.ChunkState, (byte)2) < 0)) continue;

                    StemLane? existing = isInst ? track.Inst : track.Kara;
                    if (existing != null && existing.IsFullySeparated)
                    {
                        SaveLaneIfComplete(track, existing);
                        continue;
                    }

                    var sep = SeparatorFor(laneMode);
                    if (!EnsureSeparatorReady(sep, laneMode, ct))
                    {
                        blocked = true;
                        continue;
                    }

                    var (chunkFrames, stepFrames) = LayoutFor(sep);
                    string hash8 = LaneHash(sep.LoadedModelHash8);
                    StemLane lane;
                    int chunkIdx;
                    lock (_trackLock)
                    {
                        lane = isInst ? GetOrCreateInstLane(track, chunkFrames, stepFrames, hash8) : track.Kara;
                        EnsureLaneLayout(lane, track.TotalFrames, chunkFrames, stepFrames, hash8);
                        int startChunk = isActive && lane.ChunkState.Length > 0
                            ? Math.Clamp((int)(Volatile.Read(ref _playFramePos) / Math.Max(1, lane.StepFrames)), 0, lane.ChunkState.Length - 1)
                            : 0;
                        chunkIdx = ClaimNextChunk(track, lane, startChunk);
                    }

                    if (chunkIdx < 0)
                    {
                        SaveLaneIfComplete(track, lane);
                        continue;
                    }

                    if (SeparateLaneChunk(sep, track, lane, chunkIdx, ref chunkOutScratch))
                    {
                        SaveLaneIfComplete(track, lane);
                    }
                    didWork = true;
                    workedOnActive = isActive;
                    break;
                }

                string prevState = _state;
                UpdateState();

                if (!didWork)
                {
                    EmitStatus(force: false);
                    _workerWake.Wait(blocked ? 1500 : 600, ct);
                    continue;
                }

                var snap = GetSnapshot();
                bool important = _state != prevState || snap.SeparatedPct == 100 || snap.InstSeparatedPct == 100;
                EmitStatus(force: important);

                // Adaptive pacing: yield between background chunks so active WASAPI audio never stutters
                ct.WaitHandle.WaitOne(workedOnActive ? 20 : 40);
            }
            catch (OperationCanceledException) when (ct.IsCancellationRequested)
            {
                break;
            }
            catch (Exception ex)
            {
                Logger.Error($"Separation worker error: {ex.Message}");
                _lastError = ex.Message;
                try { ct.WaitHandle.WaitOne(500); } catch { break; }
            }
        }
    }

    private void UpdateState()
    {
        if (!_enabled) { _state = "idle"; return; }
        if (!string.IsNullOrEmpty(_loadingTrackId)) { _state = "loading"; return; }

        var track = _activeTrack;
        if (track == null) { _state = "idle"; return; }
        if (_mode == "dsp" || (!_karaSep.IsLoaded && !track.FromCache)) { _state = "dsp_bridge"; return; }

        _state = track.Kara.IsReadyAt((int)Volatile.Read(ref _playFramePos)) ? "ai_active" : "dsp_bridge";
    }

    private void EmitStatus(bool force)
    {
        var now = DateTime.UtcNow;
        if (!force && (now - _lastStatusEmitUtc).TotalMilliseconds < 400) return;
        _lastStatusEmitUtc = now;
        StatusChanged?.Invoke();
    }

    private void WakeWorker()
    {
        try
        {
            if (_workerWake.CurrentCount == 0) _workerWake.Release();
        }
        catch { }
    }

    private void EnsureOutputStarted()
    {
        if (_wasapiOut != null) return;
        try
        {
            int devRate = TidalStreamFetcher.TargetSampleRate;
            try
            {
                using var enumerator = new MMDeviceEnumerator();
                using var device = enumerator.GetDefaultAudioEndpoint(DataFlow.Render, Role.Multimedia);
                int r = device.AudioClient.MixFormat.SampleRate;
                if (r >= 22050 && r <= 192000) devRate = r;
            }
            catch (Exception ex)
            {
                Logger.Warn($"Could not query native audio sample rate, defaulting to 44100Hz: {ex.Message}");
            }

            if (devRate != _outputSampleRate || _waveFormat.SampleRate != devRate)
            {
                _outputSampleRate = devRate;
                _waveFormat = WaveFormat.CreateIeeeFloatWaveFormat(devRate, TidalStreamFetcher.TargetChannels);
                _dsp = new DspVocalSuppressor(devRate);
            }

            var output = new WasapiOut(AudioClientShareMode.Shared, useEventSync: true, latency: 240);
            output.Init(this);
            output.Play();
            _wasapiOut = output;
            Logger.Info($"Opened WASAPI shared output @ {devRate}Hz 2ch (240ms event-sync buffer, native rate).");
        }
        catch (Exception ex)
        {
            Logger.Error($"Failed opening WASAPI shared output: {ex.Message}");
            _lastError = ex.Message;
        }
    }

    private void StopOutput()
    {
        var output = _wasapiOut;
        _wasapiOut = null;
        if (output != null)
        {
            try { output.Stop(); } catch { }
            try { output.Dispose(); } catch { }
        }
        if (_avrtHandle != IntPtr.Zero)
        {
            try { AvRevertMmThreadCharacteristics(_avrtHandle); } catch { }
            _avrtHandle = IntPtr.Zero;
        }
        _audioThreadId = 0;
        _playFadeGain = 0f;
        _handoffGain = 1f;
        _targetHandoffGain = 1f;
        _vocalDuckFramesRemaining = 0f;
        _disablingFadeOut = false;
        ClearPendingAudioCmds();
    }

    private float[] _mixScratch = Array.Empty<float>();

    public int Read(byte[] byteBuffer, int byteOffset, int byteCount)
    {
        int floatCount = byteCount / 4;
        if (floatCount <= 0)
        {
            Array.Clear(byteBuffer, byteOffset, byteCount);
            return byteCount;
        }
        if (_mixScratch.Length < floatCount)
        {
            _mixScratch = new float[floatCount];
        }
        ReadSamples(_mixScratch, 0, floatCount);
        Buffer.BlockCopy(_mixScratch, 0, byteBuffer, byteOffset, floatCount * 4);
        int rem = byteCount - (floatCount * 4);
        if (rem > 0)
        {
            Array.Clear(byteBuffer, byteOffset + floatCount * 4, rem);
        }
        return byteCount;
    }

    public int ReadSamples(float[] buffer, int offset, int count)
    {
        int tid = Environment.CurrentManagedThreadId;
        if (_audioThreadId != tid)
        {
            _audioThreadId = tid;
            try
            {
                Thread.CurrentThread.Priority = ThreadPriority.Highest;
                if (_avrtHandle == IntPtr.Zero)
                {
                    uint taskIdx = 0;
                    _avrtHandle = AvSetMmThreadCharacteristicsW("Pro Audio", ref taskIdx);
                }
            }
            catch { }
        }

        int stereoFrames = count / 2;
        int sr = Math.Max(22050, _outputSampleRate);
        var track = _activeTrack;
        bool wantPlay = (_enabled || _disablingFadeOut) && _playing && track != null && track.TotalFrames >= 2;

        if (_hasPendingAudioCmd)
        {
            lock (_audioCmdLock)
            {
                if (_pendingSeekFrame >= 0.0)
                {
                    Volatile.Write(ref _playFramePos, _pendingSeekFrame);
                    _pendingSeekFrame = -1.0;
                    _pendingPauseSnapFrame = -1.0;
                }
                if (_pendingSeekFade)
                {
                    _seekFadeGain = 0f;
                    _pendingSeekFade = false;
                }
                if (_pendingStartInAi)
                {
                    _aiCrossfade = 1f;
                    _wasInAiMode = true;
                    _pendingStartInAi = false;
                }
                if (_pendingDspReset)
                {
                    if (!_wasInAiMode)
                    {
                        _dsp.Reset();
                    }
                    _pendingDspReset = false;
                }
                if (_pendingHandoffFade)
                {
                    if (_pendingHandoffStart.HasValue) _handoffGain = _pendingHandoffStart.Value;
                    _targetHandoffGain = _pendingHandoffTarget;
                    _handoffRampSec = _pendingHandoffSec;
                    _pendingHandoffFade = false;
                }
                if (_pendingCancelVocalDuck)
                {
                    _vocalDuckFramesRemaining = 0f;
                    _pendingVocalDuckTransition = false;
                    _pendingCancelVocalDuck = false;
                }
                else if (_pendingVocalDuckTransition)
                {
                    ResetSmoothedGainsToUnity();
                    _vocalDuckFramesRemaining = 1.15f * sr;
                    _pendingVocalDuckTransition = false;
                }
                if (_pendingPauseSnapFrame >= 0.0 && !wantPlay && _playFadeGain <= 0.0001f)
                {
                    Volatile.Write(ref _playFramePos, _pendingPauseSnapFrame);
                    _pendingPauseSnapFrame = -1.0;
                }
                _hasPendingAudioCmd = _pendingPauseSnapFrame >= 0.0;
            }
        }

        if (!wantPlay && _playFadeGain <= 0.0001f)
        {
            _playFadeGain = 0f;
            Array.Clear(buffer, offset, count);
            return count;
        }

        if (track == null || track.TotalFrames < 2)
        {
            _playFadeGain = 0f;
            Array.Clear(buffer, offset, count);
            return count;
        }

        short[] orig = track.OriginalPcm16;
        StemLane karaLane = track.Kara;
        StemLane? instLane = track.Inst;
        short[] kara = karaLane.Pcm16;
        short[]? inst = instLane?.Pcm16;
        int totalFrames = track.TotalFrames;
        bool allowAi = _mode != "dsp" && (_karaSep.IsLoaded || track.FromCache);
        bool allowInst = allowAi && instLane != null && inst != null && inst.Length == orig.Length;

        float invSr = 1f / sr;
        float smoothStep = 55f * invSr;
        float duckSmoothStep = 1.6f * invSr;
        float crossStep = 28f * invSr;
        float seekFadeStep = 110f * invSr;
        float playFadeOutStep = invSr / 0.025f; // ~25 ms cosine pause fade
        float playFadeInStep = invSr / 0.025f;  // ~25 ms cosine resume fade
        float handoffStep = invSr / MathF.Max(0.02f, _handoffRampSec);
        double frameStep = ((double)TidalStreamFetcher.TargetSampleRate / sr) * _rateMultiplier;
        float targetLead = _targetLeadGain;
        float targetBacking = _targetBackingGain;
        float targetInst = _targetInstGain;

        for (int i = 0; i < stereoFrames; i++)
        {
            if (wantPlay)
            {
                if (_playFadeGain < 1f) _playFadeGain = MathF.Min(1f, _playFadeGain + playFadeInStep);
            }
            else
            {
                _playFadeGain = MathF.Max(0f, _playFadeGain - playFadeOutStep);
                if (_playFadeGain <= 0.0001f)
                {
                    _playFadeGain = 0f;
                    int writtenSamples = i * 2;
                    Array.Clear(buffer, offset + writtenSamples, count - writtenSamples);
                    break;
                }
            }

            if (_handoffGain < _targetHandoffGain)
            {
                _handoffGain = MathF.Min(_targetHandoffGain, _handoffGain + handoffStep);
            }
            else if (_handoffGain > _targetHandoffGain)
            {
                _handoffGain = MathF.Max(_targetHandoffGain, _handoffGain - handoffStep);
            }

            if (_disablingFadeOut)
            {
                // Melt every stem back to unity (= original mix) while fading out
                _smoothedLeadGain += (1.0f - _smoothedLeadGain) * duckSmoothStep;
                _smoothedBackingGain += (1.0f - _smoothedBackingGain) * duckSmoothStep;
                _smoothedInstGain += (1.0f - _smoothedInstGain) * duckSmoothStep;
            }
            else
            {
                float step = smoothStep;
                if (_vocalDuckFramesRemaining > 0f)
                {
                    _vocalDuckFramesRemaining -= 1f;
                    step = duckSmoothStep;
                }
                _smoothedLeadGain += (targetLead - _smoothedLeadGain) * step;
                _smoothedBackingGain += (targetBacking - _smoothedBackingGain) * step;
                _smoothedInstGain += (targetInst - _smoothedInstGain) * step;
            }

            _smoothedMasterVolume += (_targetMasterVolume - _smoothedMasterVolume) * smoothStep;
            if (_seekFadeGain < 1f) _seekFadeGain = MathF.Min(1f, _seekFadeGain + seekFadeStep);

            int f0 = (int)_playFramePos;
            if (f0 >= totalFrames - 1)
            {
                buffer[offset + i * 2] = 0f;
                buffer[offset + i * 2 + 1] = 0f;
                continue;
            }

            float frac = (float)(_playFramePos - f0);
            float origL = CubicSample(orig, f0, totalFrames, 0, frac);
            float origR = CubicSample(orig, f0, totalFrames, 1, frac);

            bool aiReady = allowAi && karaLane.IsReadyAt(f0);
            _aiCrossfade = aiReady
                ? MathF.Min(1f, _aiCrossfade + crossStep)
                : MathF.Max(0f, _aiCrossfade - crossStep);

            bool instReady = aiReady && allowInst && instLane!.IsReadyAt(f0);
            _instCrossfade = instReady
                ? MathF.Min(1f, _instCrossfade + crossStep)
                : MathF.Max(0f, _instCrossfade - crossStep);

            float outL, outR;
            float gLead = _smoothedLeadGain;
            float gBacking = _smoothedBackingGain;
            float gInst = _smoothedInstGain;

            if (_mode == "dsp")
            {
                if (_wasInAiMode)
                {
                    _dsp.Reset();
                    _wasInAiMode = false;
                }
                _dsp.ProcessSample(origL, origR, out float dspOrigL, out float dspOrigR, out float dspInstL, out float dspInstR);
                outL = dspInstL + gLead * (dspOrigL - dspInstL);
                outR = dspInstR + gLead * (dspOrigR - dspInstR);
            }
            else if (aiReady && _aiCrossfade > 0.001f)
            {
                // Steady 3-stem AI path: zero FFT work inside the real-time audio callback
                _wasInAiMode = true;
                float kL = CubicSample(kara, f0, totalFrames, 0, frac);
                float kR = CubicSample(kara, f0, totalFrames, 1, frac);

                // Until the lazy Inst_HQ_3 chunk lands, Instrumental falls back to K (backing rides the inst fader)
                float iL = kL, iR = kR;
                if (_instCrossfade > 0.001f)
                {
                    float aiIL = CubicSample(inst!, f0, totalFrames, 0, frac);
                    float aiIR = CubicSample(inst!, f0, totalFrames, 1, frac);
                    float beta = _instCrossfade >= 0.999f ? 1f : 0.5f - 0.5f * MathF.Cos(_instCrossfade * MathF.PI);
                    iL = kL + (aiIL - kL) * beta;
                    iR = kR + (aiIR - kR) * beta;
                }

                float aiMixL = StemMixer.Mix(origL, kL, iL, gLead, gBacking, gInst);
                float aiMixR = StemMixer.Mix(origR, kR, iR, gLead, gBacking, gInst);

                if (_aiCrossfade >= 0.999f)
                {
                    outL = aiMixL;
                    outR = aiMixR;
                }
                else
                {
                    // Smooth cosine fade-in from original full mix to AI stems (never metallic DSP bridge!)
                    float alpha = 0.5f - 0.5f * MathF.Cos(_aiCrossfade * MathF.PI);
                    outL = origL * (1f - alpha) + aiMixL * alpha;
                    outR = origR * (1f - alpha) + aiMixR * alpha;
                }
            }
            else
            {
                // AI chunk not ready yet -> play clean original audio while AI catches up, then crossfade in!
                _wasInAiMode = false;
                outL = origL;
                outR = origR;
            }

            float playEnv = _playFadeGain >= 0.9999f
                ? 1f
                : (_playFadeGain <= 0.0001f ? 0f : 0.5f - 0.5f * MathF.Cos(_playFadeGain * MathF.PI));
            float handoffEnv = _handoffGain >= 0.9999f
                ? 1f
                : (_handoffGain <= 0.0001f ? 0f : 0.5f - 0.5f * MathF.Cos(_handoffGain * MathF.PI));
            float gain = _smoothedMasterVolume * _seekFadeGain * playEnv * handoffEnv;
            buffer[offset + i * 2] = SoftLimit(outL * gain);
            buffer[offset + i * 2 + 1] = SoftLimit(outR * gain);

            Volatile.Write(ref _playFramePos, _playFramePos + frameStep);
        }

        if (_hasPendingAudioCmd && !wantPlay && _playFadeGain <= 0.0001f)
        {
            lock (_audioCmdLock)
            {
                if (_pendingPauseSnapFrame >= 0.0)
                {
                    Volatile.Write(ref _playFramePos, _pendingPauseSnapFrame);
                    _pendingPauseSnapFrame = -1.0;
                }
                _hasPendingAudioCmd = _pendingSeekFrame >= 0.0;
            }
        }

        return count;
    }

    public void Dispose()
    {
        try { _shutdownCts.Cancel(); } catch { }
        try { _loadCts?.Cancel(); } catch { }
        try { _preloadCts?.Cancel(); } catch { }
        try { _disableStopCts?.Cancel(); } catch { }
        WakeWorker();
        _muter.EnsureUnmuted();
        StopOutput();
        try { _workerThread?.Join(1500); } catch { }
        _karaSep.Dispose();
        _instSep.Dispose();
        _muter.Dispose();
        _shutdownCts.Dispose();
    }
}
