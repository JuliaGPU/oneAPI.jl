module oneL0

using ..APIUtils

using CEnum

using Printf

using Libdl

import ..Preferences

using GPUCompiler: ExceptionSite

using GPUToolbox: Callback

if Sys.iswindows()
    const libze_loader = "ze_loader"
else
    import Artifacts
    using NEO_jll
    using oneAPI_Level_Zero_Loader_jll
end

include("utils.jl")
include("pointer.jl")

# core API
include("common.jl")
include("libze.jl")

# level zero's structure types are often assumed to be zero-initialized (`= {}` in C).
# Julia's memory is not, so define default constructors that ensure everything is zero.
#
# at the same time, our structs are immutable, so we can't just memset to 0 and set fields.
# so instead the constructor we generate has keyword arguments for every fields, and the
# default value for every field is set to 0 (can be overridden by defining `zeroinit`).
#
# TODO: is it really required to (1) zero-initialize memory and (2) set the stype field?
#       none of these are documented...
# TODO: add support for conveniently linking extension objects in pNext
for (structure_type_enum, _) in CEnum.name_value_pairs(ze_structure_type_t)
    structure_type_name = string(structure_type_enum)
    @assert startswith(structure_type_name, "ZE_STRUCTURE_TYPE")

    T = Symbol("ze_" * lowercase(structure_type_name[19:end]) * "_t")
    if isdefined(oneL0, T)
        struct_typ = getfield(oneL0, T)

        args = Expr[]
        for field in fieldnames(struct_typ)
            field_type = fieldtype(struct_typ, field)
            field_value = if field_type == ze_structure_type_t
                :($structure_type_enum)
            else
                :(zeroinit($field_type))
            end
            push!(args, Expr(:kw, field, field_value))
        end

        @eval begin
            @inline function $T(;$(args...))
                $(T)($(fieldnames(struct_typ)...))
            end
        end
    end
end

# alternative approach: make the structs mutable, and do memset + setfield
zeroinit(::Type{T}) where {T} = convert(T, 0)
zeroinit(::Type{T}) where {T<:CEnum.Cenum} = T(0)
zeroinit(::Type{NTuple{N,T}}) where {N,T} = ntuple(_->zeroinit(T), Val(N))
zeroinit(::Type{Tuple{}}) = ()
zeroinit(::Type{ze_driver_uuid_t}) = ze_driver_uuid_t(zeroinit(NTuple{16,UInt8}))
zeroinit(::Type{ze_device_uuid_t}) = ze_device_uuid_t(zeroinit(NTuple{16,UInt8}))
zeroinit(::Type{_ze_native_kernel_uuid_t}) =
    _ze_native_kernel_uuid_t(zeroinit(NTuple{16,UInt8}))
zeroinit(::Type{ze_kernel_uuid_t}) =
    ze_kernel_uuid_t(zeroinit(NTuple{16,UInt8}), zeroinit(NTuple{16,UInt8}))

# link extension objects in pNext
function link_extensions(refs...)
    length(refs) >= 2 || return
    for (parent, child) in zip(refs[1:end-1], refs[2:end])
        pNext = Base.unsafe_convert(Ptr{Cvoid}, child)
        typ = eltype(parent)
        @assert fieldnames(typ)[2] == :pNext
        field = Base.unsafe_convert(Ptr{Cvoid}, parent) + fieldoffset(typ, 2)
        field = convert(Ptr{Ptr{Cvoid}}, field)
        unsafe_store!(field, pNext)
    end
    return
end

# core wrappers
include("error.jl")
include("driver.jl")
include("device.jl")

# Define OutOfGPUMemoryError after device.jl to ensure ZeDevice is available
export OutOfGPUMemoryError

"""
    OutOfGPUMemoryError(sz::Integer=0, dev::ZeDevice)

An operation allocated too much GPU memory.
"""
struct OutOfGPUMemoryError <: Exception
  sz::Int
  dev::Union{ZeDevice, Nothing}

  function OutOfGPUMemoryError(sz::Integer=0, dev::Union{ZeDevice, Nothing}=nothing)
    new(sz, dev)
  end
end

function Base.showerror(io::IO, err::OutOfGPUMemoryError)
    print(io, "Out of GPU memory")
    if err.sz > 0
      print(io, " trying to allocate $(Base.format_bytes(err.sz))")
    end
    if err.dev !== nothing
        print(" on device $(properties(err.dev).name)")
        if length(memory_properties(err.dev)) == 1
            # XXX: how to handle multiple memories?
            print(" with $(Base.format_bytes(only(memory_properties(err.dev)).totalSize))")
        end
    end
    return io
end

include("context.jl")
include("cmdlist.jl")
include("cmdqueue.jl")
include("fence.jl")
include("event.jl")
include("synchronization.jl")
include("barrier.jl")
include("module.jl")
include("memory.jl")
include("copy.jl")
include("residency.jl")

const functional = Ref{Bool}(false)

const validation_layer = Ref{Bool}()
const parameter_validation = Ref{Bool}()

# Master switch for the Intel LTS-stack workarounds (driver/IGC quirks on the Aurora
# LTS NEO 25.18 stack): the SPIR-V translator codegen path, strided-reduction
# materialization, command-queue drain-before-free, and disabling IGC's LdStCombine. All
# such code paths are gated on `LTS[]`, so with it disabled the package behaves like the
# upstream rolling stack.
# Default OFF (rolling stack), matching upstream: an LTS deployment opts in with
# `ONEAPI_LTS=1`. On Aurora that variable is set in the environment, and the GitHub
# Actions self-hosted (Aurora) runner sets it in ci.yml; the rolling-stack buildkite
# runner gets the default and thus actually exercises the non-LTS (:llvm back-end) path.
const LTS = Ref{Bool}(false)

# Parse a boolean-valued environment variable, accepting the same spellings for every
# oneAPI flag. Returns `default` when the variable is unset or empty. Warns (and returns
# `default`) on an unrecognized value, so a deployment that writes `ONEAPI_SYNC_EACH_SUBMISSION=on`
# — valid for the sibling `ONEAPI_LTS` — no longer silently reads as off, and a typo like
# `ONEAPI_LTS=treu` no longer silently disables the LTS path.
function parse_env_bool(name::AbstractString, default::Bool)
    haskey(ENV, name) || return default
    val = lowercase(strip(ENV[name]))
    isempty(val) && return default
    val in ("1", "true", "yes", "on") && return true
    val in ("0", "false", "no", "off") && return false
    @warn "Ignoring unrecognized boolean value for $name; using default" value = ENV[name] default
    return default
end

# The LTS IGC (2.11) miscompiles kernels that update a 2- or 4-byte aggregate (`ComplexF16`,
# `Complex{Int8}`, ...) in a loop, returning wrong values for all but the first work-item:
# its LdStCombine pass packs the fields of such values into one 32-bit lane, and copies of
# those packed fields were emitted as if they weren't. Fixed in IGC 2.26
# (intel/intel-graphics-compiler@15614f2), so the rolling stack isn't affected.
#
# IGC reads its settings once per process, at its first compilation, which may be of
# another library's module, so the environment variable has to be set before any module is
# built. The same setting is passed with every module too: NEO's on-disk compiler cache
# doesn't key on the environment, only on the build flags, and would otherwise keep serving
# kernels that were miscompiled before the workaround applied. If another library already
# compiled through IGC in this process before oneAPI.jl initialized, the setting comes too
# late. Turning the pass off costs little in our kernels.
const module_build_flags = Ref("")
function disable_broken_ldst_combine()
    if LTS[] && !haskey(ENV, "IGC_EnableLdStCombine")
        ENV["IGC_EnableLdStCombine"] = "0"
    end
    # derived from the environment every time, so that neither a package image nor a
    # re-initialization carries it over
    module_build_flags[] = get(ENV, "IGC_EnableLdStCombine", nothing) == "0" ?
        "-igc_opts 'EnableLdStCombine=0'" : ""
    return
end

# Direct submission makes NEO submit work by writing to a ring buffer the GPU polls, instead
# of with a system call. Where the kernel driver lacks VM_BIND (upstream i915, so e.g. DG2
# with i915), NEO only enables it for OpenVINO, so we offer to force it on through NEO's debug
# keys (see the performance guide). NEO reads those when it is loaded, at the latest by
# `zeInit`, so they have to be set before.
const direct_submission_forced = Ref(false)

# the driver libraries the Level Zero loader will use
driver_libraries() = filter(!isempty, strip.(split(get(ENV, "ZE_ENABLE_ALT_DRIVERS", ""), ',')))

# whether `initialize` pointed the loader at the NEO driver from NEO_jll alone
const uses_jll_driver = Ref(false)

# The version of libigc_jll, if `initialize` pointed the loader at the NEO driver from
# NEO_jll alone and both JLLs use their own artifacts, i.e. the binaries whose fixes and
# backports we know; `nothing` otherwise (e.g. with another driver in `ZE_ENABLE_ALT_DRIVERS`,
# preferences that override the JLLs' library paths, as `res/local.jl` writes, or replaced
# artifacts), and on Windows. If another library initialized the Level Zero loader first,
# the loader may use other drivers than the ones this is based on; we can't detect that.
#
# Only the compiler needs this, and looking up artifacts can't be trimmed, so don't do it in
# `initialize`.
function jll_igc_version()
    uses_jll_driver[] || return nothing
    libigc_jll = NEO_jll.libigc_jll
    in_jll_artifact(NEO_jll, "NEO", NEO_jll.libze_intel_gpu) &&
        in_jll_artifact(libigc_jll, "libigc", libigc_jll.libigc) || return nothing
    return pkgversion(libigc_jll)
end

function isinside(path, dir)
    ispath(path) && isdir(dir) || return false
    p, d = splitpath(realpath(path)), splitpath(realpath(dir))
    return length(p) > length(d) && p[1:length(d)] == d
end

# Whether `path` is in the artifact `name` that `jll`'s Artifacts.toml selects, and not in a
# replacement from `Overrides.toml` or a dev'ed JLL's `override` directory.
function in_jll_artifact(jll::Module, name::String, path::String)
    hash = Artifacts.artifact_hash(name, joinpath(pkgdir(jll), "Artifacts.toml");
                                   platform=jll.host_platform)
    hash === nothing && return false
    dir = Artifacts.artifact_path(hash; honor_overrides=false)
    return isdir(dir) && samefile(jll.artifact_dir, dir) && isinside(path, dir)
end

# Returns the environment variables it set, for the caller to remove once NEO has read them,
# so that child processes don't inherit them (and the preference decides for them too).
function configure_direct_submission()
    # precompilation doesn't need it, and shouldn't depend on the preference
    ccall(:jl_generating_output, Cint, ()) == 0 || return String[]
    pref = Preferences.load_preference(parentmodule(@__MODULE__), "direct_submission", false)
    parse_env_bool("ONEAPI_DIRECT_SUBMISSION", pref) || return String[]
    direct_submission_forced[] && return String[]
    keys = ["NEOReadDebugKeys", "EnableDirectSubmission"]
    # NEO's own settings take precedence
    any(key -> haskey(ENV, key), keys) && return String[]
    drivers = driver_libraries()
    loaded = filter(lib -> Libdl.dlopen(lib, RTLD_NOLOAD; throw_error=false) !== nothing,
                    drivers)
    if !isempty(loaded)
        @warn """Direct submission was requested, but the NEO driver has already been loaded,
                 so it can't be enabled anymore. Set the environment variables
                 `NEOReadDebugKeys=1` and `EnableDirectSubmission=1` before starting Julia
                 instead.""" loaded
    end
    length(loaded) == length(drivers) && return String[]
    foreach(key -> ENV[key] = "1", keys)
    direct_submission_forced[] = true
    return keys
end

function __init__()
    # precompilation processes only initialize the driver when a workload asks for it (see
    # `oneAPI.can_precompile`)
    precompiling = ccall(:jl_generating_output, Cint, ()) != 0
    precompiling && return
    initialize()
end

# initialize the driver, setting `functional`. `quiet` doesn't report why it isn't functional.
function initialize(; quiet::Bool=false)
    functional[] = false
    forced = String[]
    uses_jll_driver[] = false
    empty!(_reclaim_callbacks)

    # Driver handles are process-local, so nothing keyed on one may survive into another
    # process through a precompiled image.
    empty!(extension_properties_cache)
    @atomic deferred_frees.context = WeakRef()

    # Resolve the LTS master switch up front, before the driver-availability early
    # returns below: it gates codegen and behavior and must be set even on hosts
    # without a functional GPU. Default off (rolling stack); an LTS deployment such as
    # Aurora opts in with ONEAPI_LTS=1.
    LTS[] = parse_env_bool("ONEAPI_LTS", false)

    if Sys.iswindows()
        if Libdl.dlopen(libze_loader; throw_error=false) === nothing
            quiet || @error "The oneAPI Level Zero loader was not found. Please ensure the Intel GPU drivers are installed."
            return
        end
    else
        if !oneAPI_Level_Zero_Loader_jll.is_available()
            quiet || @error """No oneAPI Level Zero loader found for your platform. Currently, only Linux x86 is supported.
                      If you have a local oneAPI toolchain, you can use that; refer to the documentation for more details."""
            return
        end

        if !NEO_jll.is_available()
            quiet || @error """No oneAPI driver found for your platform. Currently, only Linux x86_64 is supported.
                      If you have a local oneAPI toolchain, you can use that; refer to the documentation for more details."""
            return
        end

        # starting with v1.29, the Level Zero loader no longer probes for the default
        # driver library name, so explicitly point it at the NEO driver from our artifacts.
        if !haskey(ENV, "ZE_ENABLE_ALT_DRIVERS")
            ENV["ZE_ENABLE_ALT_DRIVERS"] = NEO_jll.libze_intel_gpu
        end

        forced = configure_direct_submission()

        # NEO_jll doesn't load NEO, so that it reads the settings above. Load it ourselves
        # when the loader is to use it, so that libsycl (loaded later for oneMKL), which
        # carries its own Level Zero loader that loads NEO by soname, finds this module
        # also when no system NEO is installed.
        if driver_libraries() == [NEO_jll.libze_intel_gpu]
            Libdl.dlopen(NEO_jll.libze_intel_gpu, RTLD_LAZY | RTLD_DEEPBIND; throw_error=false)
            uses_jll_driver[] = true
        end
    end

    initialized = try
        zeInit(0)
        true
    catch err
        if err isa ZeError && err.code == RESULT_ERROR_INSUFFICIENT_PERMISSIONS
            # The driver could not open the GPU's render node: point at the usual fix
            # rather than printing a backtrace.
            quiet || @error """Failed to initialize oneAPI: no permission to access the GPU.
                               Make sure your user can read and write the GPU's render node in /dev/dri,
                               usually by joining the group that owns it (`render` on most systems)."""
        elseif !(err isa ZeError && err.code == RESULT_ERROR_UNINITIALIZED)
            # For other errors, still report them as errors
            quiet || @error "Failed to initialize oneAPI" exception=(err,catch_backtrace())
        end
        false
    finally
        foreach(key -> delete!(ENV, key), forced)
    end
    initialized || return

    # Check if there are actually any drivers/devices available
    try
        drv_count = Ref{UInt32}(0)
        zeDriverGet(drv_count, C_NULL)
        if drv_count[] == 0
            quiet || @info "oneAPI initialized but no drivers found. oneAPI.jl will not be functional."
            functional[] = false
            return
        end
    catch err
        quiet || @error "Failed to enumerate oneAPI drivers" exception = (err, catch_backtrace())
        functional[] = false
        return
    end

    disable_broken_ldst_combine()
    validation_layer[] = parse(Bool, get(ENV, "ZE_ENABLE_VALIDATION_LAYER", "false"))
    parameter_validation[] = parse(Bool, get(ENV, "ZE_ENABLE_PARAMETER_VALIDATION", "false"))
    SCRATCH_HEDGE[] = parse_env_bool("ONEAPI_SCRATCH_HEDGE", true)
    sync_each_submission!(parse_env_bool("ONEAPI_SYNC_EACH_SUBMISSION", false))
    functional[] = true
    return
end

end
