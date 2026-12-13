using IrodoriTts.Sampling;

namespace IrodoriTts.Server;

/// <summary>
/// Keeps the models one server holds on its GPU (the main model and Irodori-TTS v5) within the GPU's memory, and runs
/// their work one at a time (they share the codec, and one GPU runs one synthesis at a time anyway).
/// <para>
/// When a model has to be loaded (its first request, or its next request after it was taken off the GPU), in this order:
/// </para>
/// <list type="number">
/// <item>it fits next to the models already loaded, as configured: load it as configured;</item>
/// <item>every model fits in its memory-saving form (bf16): reload the others in it and load this one so;</item>
/// <item>otherwise take the other models off the GPU and load only this one (as configured when that fits alone,
/// else memory-saving). A model taken off is loaded again by its next request, which takes a few seconds.</item>
/// </list>
/// <para>
/// "Fits" counts the models' weights, the shared parts (the codec) once and one synthesis' working memory
/// (<see cref="WorkspaceBytes"/>) against <see cref="BudgetBytes"/>: the memory that was free before the server
/// loaded anything. Without a budget (not on CUDA) every model is loaded as configured and kept.
/// </para>
/// <para>
/// Why: on a 6 GB GPU the v4 model in fp32 (3 GB), the codec and v5 (1.4 GB) did not fit together; the GPU spilled into
/// shared system memory and both models became 20–80 times slower (5 s of v5 audio took 251 s instead of 3 s).
/// </para>
/// </summary>
public sealed class GpuResidency(long? budgetBytes, long workspaceBytes, Action<string> log)
{
    private readonly object _gate = new();
    private readonly List<ResidentModel> _models = new();

    /// <summary>Memory the models may use (null: no limit).</summary>
    public long? BudgetBytes { get; } = budgetBytes;

    /// <summary>Working memory of one synthesis, counted once (syntheses run one at a time).</summary>
    public long WorkspaceBytes { get; } = workspaceBytes;

    /// <summary>Memory shared by the models (the codec), counted once.</summary>
    public long SharedBytes { get; set; }

    internal void Register(ResidentModel model)
    {
        lock (_gate) _models.Add(model);
    }

    /// <summary>Forget <paramref name="model"/> and free it (after the work in progress).</summary>
    internal void Remove(ResidentModel model)
    {
        lock (_gate)
        {
            _models.Remove(model);
            model.Unload();
        }
    }

    /// <summary>Run <paramref name="work"/> on <paramref name="model"/>, loaded first when needed; one at a time.</summary>
    internal T Run<T>(ResidentModel model, Func<ISpeechEngine, T> work)
    {
        lock (_gate)
        {
            Place(model);
            return work(model.Engine!);
        }
    }

    /// <summary>Run <paramref name="work"/> when <paramref name="model"/> is loaded (does not load it).</summary>
    internal void RunIfLoaded(ResidentModel model, Action<ISpeechEngine> work)
    {
        lock (_gate)
        {
            if (model.Engine is { } engine) work(engine);
        }
    }

    /// <summary>
    /// For a model that was loaded as configured before it came under this residency (the server's main model): when
    /// it does not fit the budget so, take it off and load it again as <see cref="Place"/> decides (memory-saving).
    /// </summary>
    internal void Fit(ResidentModel model)
    {
        lock (_gate)
        {
            if (BudgetBytes is not long budget || model.Engine is null || model.MemorySaving) return;
            // Already as small as it gets (e.g. started in bf16): loading it again would only repeat the load.
            if (model.Bytes(true) >= model.Bytes(false)) return;
            long need = SharedBytes + WorkspaceBytes + model.Bytes(false)
                + _models.Where(m => m != model && m.Engine is not null).Sum(m => m.Bytes(m.MemorySaving));
            if (need <= budget) return;
            log($"[gpu] {model.Name}: as configured it does not fit ({Describe(need, budget)}); loading it again");
            model.Unload();
            Place(model);
        }
    }

    private void Place(ResidentModel model)
    {
        if (model.Engine is not null) return;
        var others = _models.Where(m => m != model && m.Engine is not null).ToList();
        if (BudgetBytes is not long budget)
        {
            model.Load(memorySaving: false);
            return;
        }

        long fixedBytes = SharedBytes + WorkspaceBytes;
        long asConfigured = fixedBytes + model.Bytes(false) + others.Sum(m => m.Bytes(m.MemorySaving));
        if (asConfigured <= budget)
        {
            log($"[gpu] {model.Name}: fits as configured ({Describe(asConfigured, budget)})");
            model.Load(memorySaving: false);
            return;
        }

        long saving = fixedBytes + model.Bytes(true) + others.Sum(m => m.Bytes(true));
        if (saving <= budget && saving < asConfigured)
        {
            log($"[gpu] {model.Name}: does not fit as configured ({Describe(asConfigured, budget)}); " +
                $"loading the models in their memory-saving form ({Describe(saving, budget)})");
            // Take them all off first, so the old and the new copy are never on the GPU together.
            var reload = others.Where(m => !m.MemorySaving).ToList();
            foreach (var m in reload) m.Unload();
            foreach (var m in reload) m.Load(memorySaving: true);
            model.Load(memorySaving: true);
            return;
        }

        long alone = fixedBytes + model.Bytes(false);
        bool savingAlone = alone > budget;
        if (others.Count == 0)
        {
            log($"[gpu] {model.Name}: {(savingAlone ? "loading in its memory-saving form" : "fits as configured")} ({Describe(savingAlone ? saving : alone, budget)})");
            model.Load(memorySaving: savingAlone);
            return;
        }
        log($"[gpu] {model.Name}: does not fit next to {string.Join(", ", others.Select(m => m.Name))} even in the memory-saving form " +
            $"({Describe(saving, budget)}); taking {(others.Count == 1 ? "it" : "them")} off the GPU until requested again" +
            (savingAlone ? $" and loading {model.Name} in its memory-saving form" : ""));
        foreach (var m in others) m.Unload();
        model.Load(memorySaving: savingAlone);
    }

    private static string Describe(long need, long budget) => $"{need / 1048576} MB needed, {budget / 1048576} MB available";
}

/// <summary>
/// A model under <see cref="GpuResidency"/>: loaded (as configured or in its memory-saving form) and taken off the
/// GPU by it. Its requests run one at a time with the other models' requests.
/// </summary>
public sealed class ResidentModel : ISpeechEngine, IDisposable
{
    private readonly GpuResidency _owner;
    private readonly Func<bool, ISpeechEngine> _load;
    private readonly Func<bool, long> _bytes;
    private ISpeechEngine? _engine;
    private bool _lastMeanFlow;

    /// <param name="load">Load the model; the argument asks for the memory-saving form.</param>
    /// <param name="bytes">The model's weights on the GPU as configured (false) or in the memory-saving form (true).</param>
    /// <param name="loaded">The model already loaded as configured (the server's main model), or null.</param>
    public ResidentModel(GpuResidency owner, string name, Func<bool, ISpeechEngine> load, Func<bool, long> bytes, ISpeechEngine? loaded = null)
    {
        _owner = owner;
        Name = name;
        _load = load;
        _bytes = bytes;
        _engine = loaded;
        _lastMeanFlow = loaded?.IsMeanFlow ?? false;
        owner.Register(this);
    }

    public string Name { get; }

    /// <summary>The loaded engine (null while the model is off the GPU).</summary>
    internal ISpeechEngine? Engine => Volatile.Read(ref _engine);

    /// <summary>Loaded in its memory-saving form.</summary>
    public bool MemorySaving { get; private set; }

    /// <summary>Loaded (on the GPU, or in memory on the CPU).</summary>
    public bool IsLoaded => Engine is not null;

    public string Description => Engine?.Description ?? $"{Name} (off the GPU; loaded again by its next request)";
    public bool IsMeanFlow => Engine?.IsMeanFlow ?? _lastMeanFlow;

    internal long Bytes(bool memorySaving) => _bytes(memorySaving);

    public SamplingResult Synthesize(SamplingRequest request) => _owner.Run(this, e => e.Synthesize(request));

    public void PrepareReference(SamplingRequest request) => _owner.RunIfLoaded(this, e => e.PrepareReference(request));

    /// <summary>Load the model now (if it is not loaded), making room for it as <see cref="GpuResidency"/> decides.</summary>
    public void EnsureLoaded() => _owner.Run(this, _ => 0);

    /// <summary>
    /// When the model was handed over already loaded as configured and does not fit the budget so, load it again
    /// as <see cref="GpuResidency"/> decides (in its memory-saving form).
    /// </summary>
    public void FitToBudget() => _owner.Fit(this);

    internal void Load(bool memorySaving)
    {
        var engine = _load(memorySaving);
        _lastMeanFlow = engine.IsMeanFlow;
        MemorySaving = memorySaving;
        Volatile.Write(ref _engine, engine);
    }

    internal void Unload()
    {
        var engine = Interlocked.Exchange(ref _engine, null);
        (engine as IDisposable)?.Dispose();
    }

    public void Dispose() => _owner.Remove(this);
}
