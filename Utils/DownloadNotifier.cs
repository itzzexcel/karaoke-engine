using System.Runtime.InteropServices;

namespace KaraokeEngine.Utils;

/// <summary>
/// Tells the user, in a small native Win32 window, what the engine is downloading for this PC (AI models, FP16
/// variants, Windows ML hardware accelerators) and how far along it is. The engine runs without a console, so
/// without this a first-time download would be invisible.
///
/// The window is pure WinAPI (no WinForms/WPF): a dark, topmost, non-activating tool window in the bottom-right
/// corner of the work area, custom-painted with GDI and double-buffered, DPI-aware per monitor. It has its own
/// thread and message loop, refreshes from shared state on a 100 ms timer, shows a short "ready" line when the
/// last download ends, then closes itself. Closing it hides it until the current downloads finish.
/// </summary>
internal static class DownloadNotifier
{
    /// <summary>Only the background daemon shows the window; console modes (--self-test etc.) just log.</summary>
    public static bool Enabled { get; set; }

    private sealed class Job
    {
        public string Title = "";
        public string Detail = "";
        public double Fraction = -1; // < 0: indeterminate
    }

    private static readonly object Sync = new();
    private static readonly SortedDictionary<int, Job> Jobs = new();
    private static int _nextId;
    private static string? _finalMessage;
    private static bool _finalOk = true;
    private static DateTime _finalUntilUtc;
    private static bool _userClosed;
    private static Thread? _uiThread;

    public static int Begin(string title, string detail = "")
    {
        if (!Enabled) return 0;
        lock (Sync)
        {
            int id = ++_nextId;
            Jobs[id] = new Job { Title = title, Detail = detail };
            _finalMessage = null;
            EnsureWindowLocked();
            return id;
        }
    }

    public static void Report(int id, double fraction, string? detail = null)
    {
        if (id == 0) return;
        lock (Sync)
        {
            if (!Jobs.TryGetValue(id, out var job)) return;
            job.Fraction = fraction < 0 ? -1 : Math.Clamp(fraction, 0, 1);
            if (detail != null) job.Detail = detail;
        }
    }

    /// <summary>Ends a job. When it was the last one, <paramref name="message"/> stays on screen for a few seconds.</summary>
    public static void End(int id, string? message, bool ok = true)
    {
        if (id == 0) return;
        lock (Sync)
        {
            if (!Jobs.Remove(id)) return;
            if (message != null)
            {
                _finalMessage = message;
                _finalOk = ok;
                _finalUntilUtc = DateTime.UtcNow.AddSeconds(ok ? 4 : 8);
            }
            if (Jobs.Count == 0)
            {
                if (_finalMessage == null) _finalUntilUtc = DateTime.UtcNow;
                _userClosed = false; // the next download may show the window again
            }
        }
    }

    private static void EnsureWindowLocked()
    {
        if (_uiThread != null || _userClosed) return;
        _uiThread = new Thread(WindowThread) { IsBackground = true, Name = "KaraokeDownloadWindow" };
        _uiThread.SetApartmentState(ApartmentState.STA);
        _uiThread.Start();
    }

    // ---------------------------------------------------------------- window thread

    private const string ClassName = "KaraokeEngineDownloadWindow";
    private const int LogicalWidth = 400;
    private const int LogicalHeight = 104;
    private const uint TimerId = 1;

    private static readonly WndProcDelegate WndProcKeepAlive = WndProc; // must outlive the window
    // Per window thread: a closing window's thread may still be cleaning up while the next one starts
    [ThreadStatic] private static IntPtr _font;
    [ThreadStatic] private static IntPtr _fontSmall;
    [ThreadStatic] private static int _dpi;

    private static void WindowThread()
    {
        try
        {
            _dpi = 96;
            try { SetThreadDpiAwarenessContext(new IntPtr(-4)); } catch { } // PER_MONITOR_AWARE_V2 (Win10 1703+)

            IntPtr hInstance = GetModuleHandleW(null);
            var wc = new WNDCLASSEXW
            {
                cbSize = (uint)Marshal.SizeOf<WNDCLASSEXW>(),
                lpfnWndProc = Marshal.GetFunctionPointerForDelegate(WndProcKeepAlive),
                hInstance = hInstance,
                hCursor = LoadCursorW(IntPtr.Zero, new IntPtr(32512)), // IDC_ARROW
                lpszClassName = ClassName,
            };
            RegisterClassExW(ref wc); // fails harmlessly when already registered by an earlier window

            const uint style = WS_CAPTION | WS_SYSMENU | WS_POPUP;
            const uint exStyle = WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;
            IntPtr hwnd = CreateWindowExW(exStyle, ClassName, "Karaoke Engine", style,
                0, 0, LogicalWidth, LogicalHeight, IntPtr.Zero, IntPtr.Zero, hInstance, IntPtr.Zero);
            if (hwnd == IntPtr.Zero) return;

            _dpi = SafeGetDpi(hwnd);
            int useDark = 1;
            try { DwmSetWindowAttribute(hwnd, 20, ref useDark, sizeof(int)); } catch { } // DWMWA_USE_IMMERSIVE_DARK_MODE
            CreateFonts();
            PlaceBottomRight(hwnd, style, exStyle);
            ShowWindow(hwnd, 4); // SW_SHOWNOACTIVATE
            SetTimer(hwnd, new UIntPtr(TimerId), 100, IntPtr.Zero);

            while (GetMessageW(out MSG msg, IntPtr.Zero, 0, 0) > 0)
            {
                TranslateMessage(ref msg);
                DispatchMessageW(ref msg);
            }
        }
        catch (Exception ex)
        {
            Logger.Warn($"Download window failed: {ex.Message}");
        }
        finally
        {
            DeleteFonts();
            lock (Sync) { if (_uiThread == Thread.CurrentThread) _uiThread = null; }
        }
    }

    private static int SafeGetDpi(IntPtr hwnd)
    {
        try { int d = (int)GetDpiForWindow(hwnd); return d > 0 ? d : 96; } catch { return 96; }
    }

    private static int Scale(int logical) => logical * _dpi / 96;

    private static void CreateFonts()
    {
        DeleteFonts();
        _font = CreateFontW(-Scale(15), 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 5, 0, "Segoe UI"); // CLEARTYPE_QUALITY
        _fontSmall = CreateFontW(-Scale(12), 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 5, 0, "Segoe UI");
    }

    private static void DeleteFonts()
    {
        if (_font != IntPtr.Zero) { DeleteObject(_font); _font = IntPtr.Zero; }
        if (_fontSmall != IntPtr.Zero) { DeleteObject(_fontSmall); _fontSmall = IntPtr.Zero; }
    }

    private static void PlaceBottomRight(IntPtr hwnd, uint style, uint exStyle)
    {
        var rc = new RECT { Left = 0, Top = 0, Right = Scale(LogicalWidth), Bottom = Scale(LogicalHeight) };
        try { AdjustWindowRectExForDpi(ref rc, style, false, exStyle, (uint)_dpi); }
        catch { AdjustWindowRectEx(ref rc, style, false, exStyle); }
        int w = rc.Right - rc.Left, h = rc.Bottom - rc.Top;

        var work = new RECT();
        SystemParametersInfoW(0x0030, 0, ref work, 0); // SPI_GETWORKAREA (primary monitor)
        int margin = Scale(16);
        SetWindowPos(hwnd, new IntPtr(-1), work.Right - w - margin, work.Bottom - h - margin, w, h, 0x0010); // HWND_TOPMOST, SWP_NOACTIVATE
    }

    private static IntPtr WndProc(IntPtr hwnd, uint msg, IntPtr wParam, IntPtr lParam)
    {
        switch (msg)
        {
            case WM_TIMER:
                bool close;
                lock (Sync)
                {
                    close = Jobs.Count == 0 && DateTime.UtcNow >= _finalUntilUtc;
                    if (close) _uiThread = null; // a Begin() from now on starts a fresh window
                }
                if (close) DestroyWindow(hwnd);
                else InvalidateRect(hwnd, IntPtr.Zero, false);
                return IntPtr.Zero;

            case WM_CLOSE:
                lock (Sync)
                {
                    // Hidden until these downloads finish; they keep running
                    _userClosed = Jobs.Count > 0;
                    _uiThread = null;
                }
                DestroyWindow(hwnd);
                return IntPtr.Zero;

            case WM_DESTROY:
                KillTimer(hwnd, new UIntPtr(TimerId));
                PostQuitMessage(0);
                return IntPtr.Zero;

            case WM_DPICHANGED:
                _dpi = (int)((ulong)wParam & 0xFFFF);
                CreateFonts();
                var suggested = Marshal.PtrToStructure<RECT>(lParam);
                SetWindowPos(hwnd, IntPtr.Zero, suggested.Left, suggested.Top,
                    suggested.Right - suggested.Left, suggested.Bottom - suggested.Top, 0x0014); // NOZORDER | NOACTIVATE
                return IntPtr.Zero;

            case WM_ERASEBKGND:
                return new IntPtr(1); // painted fully in WM_PAINT (no flicker)

            case WM_PAINT:
                Paint(hwnd);
                return IntPtr.Zero;
        }
        return DefWindowProcW(hwnd, msg, wParam, lParam);
    }

    private static void Paint(IntPtr hwnd)
    {
        IntPtr hdc = BeginPaint(hwnd, out PAINTSTRUCT ps);
        try
        {
            GetClientRect(hwnd, out RECT client);
            int w = client.Right, h = client.Bottom;
            IntPtr mem = CreateCompatibleDC(hdc);
            IntPtr bmp = CreateCompatibleBitmap(hdc, w, h);
            IntPtr oldBmp = SelectObject(mem, bmp);

            string title, detail;
            double fraction;
            bool finished, ok;
            lock (Sync)
            {
                var first = Jobs.Values.FirstOrDefault();
                finished = first == null;
                ok = _finalOk;
                if (first != null)
                {
                    title = first.Title;
                    fraction = first.Fraction;
                    detail = first.Detail + (Jobs.Count > 1 ? $"   (+{Jobs.Count - 1} more)" : "");
                }
                else
                {
                    title = _finalMessage ?? "Done";
                    fraction = 1;
                    detail = ok ? "You can keep listening: this only happens once." : "Karaoke keeps working with what is already installed.";
                }
            }

            Fill(mem, 0, 0, w, h, Rgb(32, 32, 32));
            SetBkMode(mem, 1); // TRANSPARENT
            int pad = Scale(16);

            SelectObject(mem, _font);
            SetTextColor(mem, Rgb(240, 240, 240));
            var titleRc = new RECT { Left = pad, Top = Scale(14), Right = w - pad, Bottom = Scale(36) };
            DrawTextW(mem, title, -1, ref titleRc, DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

            SelectObject(mem, _fontSmall);
            SetTextColor(mem, Rgb(170, 170, 170));
            var detailRc = new RECT { Left = pad, Top = Scale(40), Right = w - pad, Bottom = Scale(60) };
            DrawTextW(mem, detail, -1, ref detailRc, DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

            // Progress bar: rounded-feel flat track + accent fill; indeterminate = sliding segment
            int barTop = Scale(72), barH = Scale(6), barL = pad, barR = w - pad, barW = barR - barL;
            Fill(mem, barL, barTop, barW, barH, Rgb(62, 62, 62));
            uint accent = finished ? (ok ? Rgb(76, 194, 120) : Rgb(232, 96, 96)) : Rgb(64, 156, 255);
            if (fraction >= 0)
            {
                Fill(mem, barL, barTop, (int)(barW * fraction), barH, accent);
            }
            else
            {
                int seg = barW / 4;
                int pos = (int)(Environment.TickCount64 / 4 % (barW + seg)) - seg;
                int x0 = Math.Max(barL, barL + pos), x1 = Math.Min(barR, barL + pos + seg);
                if (x1 > x0) Fill(mem, x0, barTop, x1 - x0, barH, accent);
            }

            BitBlt(hdc, 0, 0, w, h, mem, 0, 0, 0x00CC0020); // SRCCOPY
            SelectObject(mem, oldBmp);
            DeleteObject(bmp);
            DeleteDC(mem);
        }
        finally
        {
            EndPaint(hwnd, ref ps);
        }
    }

    private static uint Rgb(int r, int g, int b) => (uint)(r | (g << 8) | (b << 16));

    private static void Fill(IntPtr hdc, int x, int y, int w, int h, uint color)
    {
        if (w <= 0 || h <= 0) return;
        var rc = new RECT { Left = x, Top = y, Right = x + w, Bottom = y + h };
        IntPtr brush = CreateSolidBrush(color);
        FillRect(hdc, ref rc, brush);
        DeleteObject(brush);
    }

    // ---------------------------------------------------------------- Win32 interop

    private delegate IntPtr WndProcDelegate(IntPtr hwnd, uint msg, IntPtr wParam, IntPtr lParam);

    private const uint WS_POPUP = 0x80000000, WS_CAPTION = 0x00C00000, WS_SYSMENU = 0x00080000;
    private const uint WS_EX_TOPMOST = 0x00000008, WS_EX_TOOLWINDOW = 0x00000080, WS_EX_NOACTIVATE = 0x08000000;
    private const uint WM_DESTROY = 0x0002, WM_PAINT = 0x000F, WM_CLOSE = 0x0010, WM_ERASEBKGND = 0x0014,
        WM_TIMER = 0x0113, WM_DPICHANGED = 0x02E0;
    private const uint DT_SINGLELINE = 0x20, DT_NOPREFIX = 0x800, DT_END_ELLIPSIS = 0x8000;

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct WNDCLASSEXW
    {
        public uint cbSize, style;
        public IntPtr lpfnWndProc;
        public int cbClsExtra, cbWndExtra;
        public IntPtr hInstance, hIcon, hCursor, hbrBackground;
        public string? lpszMenuName;
        public string lpszClassName;
        public IntPtr hIconSm;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct RECT { public int Left, Top, Right, Bottom; }

    [StructLayout(LayoutKind.Sequential)]
    private struct MSG
    {
        public IntPtr hwnd;
        public uint message;
        public IntPtr wParam, lParam;
        public uint time;
        public int ptX, ptY;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PAINTSTRUCT
    {
        public IntPtr hdc;
        public int fErase;
        public RECT rcPaint;
        public int fRestore, fIncUpdate;
        [MarshalAs(UnmanagedType.ByValArray, SizeConst = 32)] public byte[] rgbReserved;
    }

    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern ushort RegisterClassExW(ref WNDCLASSEXW wc);
    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr CreateWindowExW(uint exStyle, string cls, string title, uint style, int x, int y, int w, int h,
        IntPtr parent, IntPtr menu, IntPtr hInstance, IntPtr param);
    [DllImport("user32.dll")] private static extern IntPtr DefWindowProcW(IntPtr hwnd, uint msg, IntPtr wParam, IntPtr lParam);
    [DllImport("user32.dll")] private static extern int GetMessageW(out MSG msg, IntPtr hwnd, uint min, uint max);
    [DllImport("user32.dll")] private static extern bool TranslateMessage(ref MSG msg);
    [DllImport("user32.dll")] private static extern IntPtr DispatchMessageW(ref MSG msg);
    [DllImport("user32.dll")] private static extern void PostQuitMessage(int code);
    [DllImport("user32.dll")] private static extern bool DestroyWindow(IntPtr hwnd);
    [DllImport("user32.dll")] private static extern bool ShowWindow(IntPtr hwnd, int cmd);
    [DllImport("user32.dll")] private static extern bool SetWindowPos(IntPtr hwnd, IntPtr after, int x, int y, int w, int h, uint flags);
    [DllImport("user32.dll")] private static extern UIntPtr SetTimer(IntPtr hwnd, UIntPtr id, uint ms, IntPtr proc);
    [DllImport("user32.dll")] private static extern bool KillTimer(IntPtr hwnd, UIntPtr id);
    [DllImport("user32.dll")] private static extern bool InvalidateRect(IntPtr hwnd, IntPtr rect, bool erase);
    [DllImport("user32.dll")] private static extern IntPtr BeginPaint(IntPtr hwnd, out PAINTSTRUCT ps);
    [DllImport("user32.dll")] private static extern bool EndPaint(IntPtr hwnd, ref PAINTSTRUCT ps);
    [DllImport("user32.dll")] private static extern bool GetClientRect(IntPtr hwnd, out RECT rc);
    [DllImport("user32.dll")] private static extern int FillRect(IntPtr hdc, ref RECT rc, IntPtr brush);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int DrawTextW(IntPtr hdc, string text, int len, ref RECT rc, uint format);
    [DllImport("user32.dll")] private static extern IntPtr LoadCursorW(IntPtr hInstance, IntPtr name);
    [DllImport("user32.dll")] private static extern uint GetDpiForWindow(IntPtr hwnd);
    [DllImport("user32.dll")] private static extern IntPtr SetThreadDpiAwarenessContext(IntPtr ctx);
    [DllImport("user32.dll")] private static extern bool AdjustWindowRectExForDpi(ref RECT rc, uint style, bool menu, uint exStyle, uint dpi);
    [DllImport("user32.dll")] private static extern bool AdjustWindowRectEx(ref RECT rc, uint style, bool menu, uint exStyle);
    [DllImport("user32.dll")] private static extern bool SystemParametersInfoW(uint action, uint param, ref RECT rc, uint winIni);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] private static extern IntPtr GetModuleHandleW(string? name);
    [DllImport("dwmapi.dll")] private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int value, int size);
    [DllImport("gdi32.dll")] private static extern IntPtr CreateCompatibleDC(IntPtr hdc);
    [DllImport("gdi32.dll")] private static extern IntPtr CreateCompatibleBitmap(IntPtr hdc, int w, int h);
    [DllImport("gdi32.dll")] private static extern IntPtr SelectObject(IntPtr hdc, IntPtr obj);
    [DllImport("gdi32.dll")] private static extern bool DeleteObject(IntPtr obj);
    [DllImport("gdi32.dll")] private static extern bool DeleteDC(IntPtr hdc);
    [DllImport("gdi32.dll")] private static extern bool BitBlt(IntPtr dst, int x, int y, int w, int h, IntPtr src, int sx, int sy, uint rop);
    [DllImport("gdi32.dll")] private static extern IntPtr CreateSolidBrush(uint color);
    [DllImport("gdi32.dll")] private static extern int SetBkMode(IntPtr hdc, int mode);
    [DllImport("gdi32.dll")] private static extern uint SetTextColor(IntPtr hdc, uint color);
    [DllImport("gdi32.dll", CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateFontW(int h, int w, int esc, int orient, int weight, uint italic, uint underline, uint strike,
        uint charset, uint outPrecision, uint clipPrecision, uint quality, uint pitchAndFamily, string face);
}
