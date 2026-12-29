isdebug(group) = Base.CoreLogging.current_logger_for_env(Base.CoreLogging.Debug, group, oneL0) !== nothing

# Opt-out knob for the scratch hedge (`scratch_hedge!` in src/compiler/execution.jl):
# NEO's scratch-buffer allocation has no error path — on failure the process aborts —
# so the hedge drains garbage right before the first submission that triggers it.
# Initialized from ONEAPI_SCRATCH_HEDGE in `__init__`; default on.
const SCRATCH_HEDGE = Ref{Bool}(true)

# number of times the hedge actually drained; observable for tests
const SCRATCH_HEDGE_COUNT = Threads.Atomic{Int}(0)

# Registered callbacks invoked during memory reclamation (e.g., flushing deferred MKL
# sparse handle releases).  Extensions like oneMKL can register cleanup functions here
# so they run when Level Zero reports OOM or when proactive GC fires.  They do so on first
# use, so that trimmed programs only contain the ones they need.  Stored along with the
# function itself, to only register it once.
const _reclaim_callbacks = Pair{Any,Callback}[]
const _reclaim_callbacks_lock = Threads.SpinLock()  # used by finalizers, which can't yield

# (with the lock held)
has_reclaim_callback(f) = any(entry -> first(entry) === f, _reclaim_callbacks)

function register_reclaim_callback!(f::F) where {F}
    Base.@lock(_reclaim_callbacks_lock, has_reclaim_callback(f)) && return
    callback = Callback(f)  # can compile, so not while holding the lock
    Base.@lock _reclaim_callbacks_lock begin
        has_reclaim_callback(f) ||
            push!(_reclaim_callbacks, Pair{Any,Callback}(f, callback))
    end
    return
end

export trim_pools!
function trim_pools! end    # defined in src/pool.jl

function _run_reclaim_callbacks()
    try
        trim_pools!()
    catch err
        report_reclaim_error(err)
    end
    for (_, cb) in Base.@lock(_reclaim_callbacks_lock, copy(_reclaim_callbacks))
        try
            cb()
        catch err
            report_reclaim_error(err)
        end
    end
    return
end

# (this can be called from a finalizer, which can't use the logging system)
report_reclaim_error(@nospecialize(err)) =
    Base.showerror_nostdio(err, "WARNING: Error while reclaiming memory")

function retry_reclaim(f, isfailed)
    ret = f()

    # slow path, incrementally reclaiming more memory until we succeed
    if isfailed(ret)
        phase = 1
        while true
            if phase == 1
                GC.gc(false)
            elseif phase == 2
                GC.gc(true)
            elseif phase == 3
                # After GC, finalizers may have deferred resource releases (e.g., MKL
                # sparse handles).  Flush them now, then GC again to free the memory
                # those releases made available.
                _run_reclaim_callbacks()
                GC.gc(true)
            else
                break
            end
            # finalizers may only have deferred freeing memory
            sweep_deferred_frees()
            phase += 1

            ret = f()
            isfailed(ret) || break
        end
    end

    ret
end
