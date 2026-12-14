using System.Runtime.CompilerServices;

namespace KaraokeEngine.Audio;

/// <summary>
/// Per-stem gains (0..1) for the 3-stem mixer.
/// Lead = Original - Karaoke, Backing = Karaoke - Instrumental, Instrumental = Instrumental.
/// </summary>
internal readonly record struct StemGains(float Lead, float Backing, float Instrumental)
{
    public static readonly StemGains Unity = new(1f, 1f, 1f);

    /// <summary>
    /// The Inst_HQ_3 stem is only needed when Backing and Instrumental are mixed at different levels;
    /// otherwise gB*(K-I) + gI*I == gI*K and the KARA_2 stem alone is enough.
    /// </summary>
    public bool NeedsInstrumentalStem => MathF.Abs(Backing - Instrumental) > 0.01f;

    public StemGains Clamped() => new(
        Math.Clamp(Lead, 0f, 1f),
        Math.Clamp(Backing, 0f, 1f),
        Math.Clamp(Instrumental, 0f, 1f));
}

internal static class StemMixer
{
    /// <summary>
    /// Mixes one sample from the original mix (o), the KARA_2 output (k = instrumental + backing)
    /// and the effective instrumental (i). With all gains at 1 the result equals o exactly.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Mix(float o, float k, float i, float gLead, float gBacking, float gInst)
        => gLead * (o - k) + gBacking * (k - i) + gInst * i;
}
