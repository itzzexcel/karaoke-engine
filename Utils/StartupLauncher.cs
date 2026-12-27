using System;
using System.IO;
using System.Text;

namespace KaraokeEngine.Utils;

/// <summary>
/// Starts the engine at logon without a console window. A Run entry cannot ask for a hidden window, and hiding it
/// from inside the process does not work when Windows Terminal is the default console, so the entry runs a small
/// script that uses Start-Process instead. The command lives in a file because Run entries are limited to 260 characters.
/// </summary>
internal static class StartupLauncher
{
    public static readonly string ScriptPath = Path.Combine(Logger.AppDirectory, "startup.ps1");

    /// <summary>Writes the script and returns the command line for the Run entry.</summary>
    public static string Install(string exePath)
    {
        Directory.CreateDirectory(Logger.AppDirectory);
        // Windows PowerShell only reads UTF-8 correctly with a BOM, and the path may have accents
        File.WriteAllText(ScriptPath, BuildScript(exePath), new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
        return $"powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File \"{ScriptPath}\"";
    }

    public static void Uninstall() => File.Delete(ScriptPath);

    internal static string BuildScript(string exePath)
    {
        string directory = Path.GetDirectoryName(exePath) ?? "";
        return $"Start-Process -FilePath {Quote(exePath)} -WorkingDirectory {Quote(directory)} -WindowStyle Hidden{Environment.NewLine}";
    }

    private static string Quote(string value) => $"'{value.Replace("'", "''")}'";
}
