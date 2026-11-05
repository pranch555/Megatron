# After ANY start or resume of training on the RTX laptop. Windows put the windowless process on the slow cores: 1,400 steps/s against 4,000. Lasts as long as the process.
Add-Type @"
using System; using System.Runtime.InteropServices;
public class PT {
  [StructLayout(LayoutKind.Sequential)] public struct S { public uint Version; public uint ControlMask; public uint StateMask; }
  [DllImport("kernel32.dll", SetLastError=true)] public static extern IntPtr OpenProcess(uint a, bool i, int p);
  [DllImport("kernel32.dll", SetLastError=true)] public static extern bool SetProcessInformation(IntPtr h, int c, ref S s, int n);
  [DllImport("kernel32.dll")] public static extern bool CloseHandle(IntPtr h);
  public static bool NoThrottle(int pid) { IntPtr h = OpenProcess(0x0200, false, pid); S s = new S(); s.Version=1; s.ControlMask=1; s.StateMask=0; bool r = SetProcessInformation(h, 4, ref s, 12); CloseHandle(h); return r; }
}
"@
$py = Get-CimInstance Win32_Process -Filter "Name='python.exe'"
$tr = ($py | Where-Object { $_.CommandLine -match 'num_envs 4096' }).ProcessId
$ck = ($py | Where-Object { $_.CommandLine -match 'num_envs 64' }).ProcessId
"train ${tr} not throttled " + [PT]::NoThrottle($tr)
$p = Get-Process -Id $tr; $p.PriorityClass = 'AboveNormal'; $p.ProcessorAffinity = [IntPtr]0xFFFF
"train now priority $($p.PriorityClass), cores mask 0x{0:X}" -f [int64]$p.ProcessorAffinity
if ($ck) { $q = Get-Process -Id $ck; $q.ProcessorAffinity = [IntPtr]0xFFF0000; "check ${ck} on the slow cores, mask 0x{0:X}" -f [int64]$q.ProcessorAffinity }
Get-Date -Format HH:mm:ss
