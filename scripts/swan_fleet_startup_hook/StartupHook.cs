// Source-only until protected launch and complete broker Readiness are deployed.
using System.ComponentModel;
using System.Globalization;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

[assembly: InternalsVisibleTo("FleetStartupHook.Tests")]

// The CLR requires this exact global type and method shape.
internal static class StartupHook
{
    public static void Initialize()
    {
        try
        {
            Prepare(Assembly.GetEntryAssembly()?.GetName().Name, () =>
            {
                using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(15));
                PreMainAdmission.AdmitAsync("/run/c-models-fleet/admission.sock", 0, deadline.Token)
                    .GetAwaiter().GetResult();
            });
        }
        catch
        {
            try { Console.Error.WriteLine("c-models: pre-main Worker admission denied"); }
            finally { Environment.Exit(78); }
        }
    }

    internal static void Prepare(string? entry, Action admit)
    {
        if (string.IsNullOrEmpty(entry)) throw new IOException("Unknown entry assembly.");
        if (entry != "Runner.Worker") return;
        admit();
        // Listener keeps its mandatory hook. This admitted Worker's children
        // remain covered by its retained lease without requiring .NET 8.
        Environment.SetEnvironmentVariable("DOTNET_STARTUP_HOOKS", null);
    }
}

internal static class PreMainAdmission
{
    private const int SolSocket = 1;
    private const int SoPeerCred = 17;
    private const int SoPeerPidFd = 77;
    private const int MaxResponse = 4096;
    private static readonly byte[] Request = Encoding.ASCII.GetBytes("{\"action\":\"ci-pre-main\"}\n");
    private static readonly byte[] Accepted = Encoding.ASCII.GetBytes("{\"ok\":true,\"accepted\":true}\n");

    // Parameters are for explicit in-process transport tests. Initialize above
    // has fixed production policy, no environment/CLI override or retry path.
    internal static async Task AdmitAsync(string path, uint expectedUid, CancellationToken deadline)
    {
        if (!OperatingSystem.IsLinux()) throw new PlatformNotSupportedException("Linux is required.");
        deadline.ThrowIfCancellationRequested();
        using var connection = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        await connection.ConnectAsync(new UnixDomainSocketEndPoint(path), deadline).ConfigureAwait(false);
        using var peer = BindPeer(connection, expectedUid);
        var sent = 0;
        while (sent != Request.Length)
        {
            var count = await connection.SendAsync(Request.AsMemory(sent), SocketFlags.None, deadline).ConfigureAwait(false);
            if (count == 0) throw new IOException("Request transmission stopped.");
            sent += count;
        }
        connection.Shutdown(SocketShutdown.Send);
        var response = new byte[MaxResponse + 1];
        var used = 0;
        while (true)
        {
            var count = await connection.ReceiveAsync(response.AsMemory(used), SocketFlags.None, deadline).ConfigureAwait(false);
            if (count == 0) break;
            used += count;
            if (used > MaxResponse) throw new IOException("Oversized broker reply.");
        }
        deadline.ThrowIfCancellationRequested();
        RequireAlive(peer);
        if (!response.AsSpan(0, used).SequenceEqual(Accepted))
            throw new IOException("Broker did not acknowledge admission exactly.");
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Credentials
    {
        public int Pid;
        public uint Uid;
        public uint Gid;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct PollDescriptor
    {
        public int Fd;
        public short Events;
        public short ReturnedEvents;
    }

    [DllImport("libc", EntryPoint = "getsockopt", SetLastError = true)]
    private static extern int GetCredentials(SafeSocketHandle socket, int level, int option,
        ref Credentials value, ref uint length);
    [DllImport("libc", EntryPoint = "getsockopt", SetLastError = true)]
    private static extern int GetPeerDescriptor(SafeSocketHandle socket, int level, int option,
        ref int value, ref uint length);
    [DllImport("libc", EntryPoint = "fcntl", SetLastError = true)]
    private static extern int DescriptorFlags(SafeFileHandle fd, int command, int value);
    [DllImport("libc", EntryPoint = "poll", SetLastError = true)]
    private static extern int Poll(ref PollDescriptor descriptor, nuint count, int timeout);

    internal static SafeFileHandle BindPeer(Socket connection, uint expectedUid)
    {
        var credentials = new Credentials();
        uint length = 12;
        if (GetCredentials(connection.SafeHandle, SolSocket, SoPeerCred, ref credentials, ref length) != 0)
            throw new Win32Exception(Marshal.GetLastPInvokeError());
        if (length != 12 || credentials.Pid < 1 || credentials.Uid != expectedUid)
            throw new IOException("Unexpected broker credentials.");
        var descriptor = -1;
        length = 4;
        if (GetPeerDescriptor(connection.SafeHandle, SolSocket, SoPeerPidFd, ref descriptor, ref length) != 0)
            throw new Win32Exception(Marshal.GetLastPInvokeError());
        var held = new SafeFileHandle((nint)descriptor, ownsHandle: true);
        try
        {
            if (length != 4 || descriptor < 0) throw new IOException("Invalid broker pidfd.");
            var flags = DescriptorFlags(held, 1, 0); // F_GETFD
            if (flags < 0 || DescriptorFlags(held, 2, flags | 1) != 0 || // F_SETFD, FD_CLOEXEC
                (DescriptorFlags(held, 1, 0) & 1) != 1)
                throw new IOException("Broker pidfd is not close-on-exec.");
            using var input = new FileStream($"/proc/thread-self/fdinfo/{descriptor}", FileMode.Open, FileAccess.Read);
            var bytes = new byte[4097];
            var count = input.ReadAtLeast(bytes, bytes.Length, throwOnEndOfStream: false);
            if (count > 4096) throw new IOException("Oversized pidfd metadata.");
            var lines = Encoding.ASCII.GetString(bytes, 0, count).Split('\n')
                .Where(line => line.StartsWith("Pid:", StringComparison.Ordinal)).ToArray();
            if (lines.Length != 1 || lines[0][4..].Trim() != credentials.Pid.ToString(CultureInfo.InvariantCulture))
                throw new IOException("Broker pidfd does not match socket credentials.");
            RequireAlive(held);
            return held;
        }
        catch
        {
            held.Dispose();
            throw;
        }
    }

    internal static void RequireAlive(SafeFileHandle peer)
    {
        if (peer.IsClosed || peer.IsInvalid) throw new IOException("Broker pidfd is closed.");
        // This method owns no shared handle alias; AdmitAsync retains it through
        // the final check and disposes it only after this call completes.
        var descriptor = new PollDescriptor { Fd = checked((int)peer.DangerousGetHandle()), Events = 1 };
        if (Poll(ref descriptor, 1, 0) != 0) throw new IOException("Broker peer exited or became unavailable.");
    }
}
