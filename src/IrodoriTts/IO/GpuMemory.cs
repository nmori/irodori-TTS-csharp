using System.Runtime.InteropServices;
using TorchSharp;
using static TorchSharp.torch;

namespace IrodoriTts.IO;

/// <summary>
/// Memory of the CUDA GPU (<c>cudaMemGetInfo</c> of the CUDA runtime LibTorch loaded; TorchSharp does not expose it)
/// and the size a checkpoint's weights take once loaded, so a server can tell whether models fit before loading them.
/// </summary>
public static class GpuMemory
{
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int MemGetInfo(out nuint free, out nuint total);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int GetDevice(out int device);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int SetDevice(int device);

    private static readonly string[] RuntimeNames = OperatingSystem.IsWindows()
        ? ["cudart64_12", "cudart64_13", "cudart64_110"]
        : ["libcudart.so.12", "libcudart.so.13", "libcudart.so"];

    /// <summary>
    /// Free and total bytes of the CUDA device <paramref name="device"/> (the first one when null or not CUDA), or null
    /// (no CUDA, or the CUDA runtime library is not found). The device's CUDA context is created first (a tiny
    /// allocation), so its own memory counts as used.
    /// </summary>
    public static (long Free, long Total)? Query(Device? device = null)
    {
        try
        {
            if (!torch.cuda.is_available()) return null;
            int index = device is { type: DeviceType.CUDA, index: > 0 } d ? d.index : 0;
            using (torch.zeros(1, device: torch.device(DeviceType.CUDA, index))) { }
            foreach (var name in RuntimeNames)
            {
                if (!NativeLibrary.TryLoad(name, out var lib)) continue;
                if (!NativeLibrary.TryGetExport(lib, "cudaMemGetInfo", out var fn)) continue;
                var memGetInfo = Marshal.GetDelegateForFunctionPointer<MemGetInfo>(fn);
                // cudaMemGetInfo answers for the thread's current device: make it the one asked for, then put it back.
                int previous = 0;
                bool switched = false;
                if (NativeLibrary.TryGetExport(lib, "cudaGetDevice", out var get) && NativeLibrary.TryGetExport(lib, "cudaSetDevice", out var set))
                {
                    var getDevice = Marshal.GetDelegateForFunctionPointer<GetDevice>(get);
                    var setDevice = Marshal.GetDelegateForFunctionPointer<SetDevice>(set);
                    if (getDevice(out previous) == 0 && previous != index) switched = setDevice(index) == 0;
                    try
                    {
                        if (previous != index && !switched) continue;  // cannot measure that device with this runtime
                        if (memGetInfo(out var free, out var total) == 0) return ((long)free, (long)total);
                    }
                    finally
                    {
                        if (switched) setDevice(previous);
                    }
                }
                else if (index == 0 && memGetInfo(out var free, out var total) == 0)
                {
                    return ((long)free, (long)total);
                }
            }
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or ExternalException or InvalidOperationException)
        {
        }
        return null;
    }

    /// <summary>
    /// Bytes the weights of <paramref name="checkpoint"/> take once loaded in <paramref name="dtype"/>: floating-point
    /// tensors are converted to it; integer and float8 tensors (quantized weights, codes) keep their size.
    /// </summary>
    public static long EstimateWeightBytes(string checkpoint, ScalarType dtype)
    {
        long floatSize = dtype is ScalarType.BFloat16 or ScalarType.Float16 ? 2 : 4;
        using var st = new SafeTensorsFile(checkpoint);
        long sum = 0;
        foreach (var key in st.Keys)
        {
            long n = st.GetShape(key).Aggregate(1L, (a, b) => a * b);
            sum += n * st.GetDType(key) switch
            {
                "I8" or "U8" or "BOOL" or "F8_E4M3" or "F8_E5M2" => 1,
                "I16" or "U16" => 2,
                "I32" or "U32" => 4,
                "I64" or "U64" => 8,
                _ => floatSize,
            };
        }
        return sum;
    }
}
