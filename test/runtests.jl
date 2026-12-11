# Master test runner.
#
# Robustly binds the KinetixSLAM package so the same file works whether it is
# executed under `Pkg.test()` inside the package CI (where `using KinetixSLAM`
# is available) or started with `include("src/KinetixSLAM.jl")` locally.
module KinetixRuntests

using Test

if !isdefined(@__MODULE__, :KinetixSLAM)
    try
        eval(:(using KinetixSLAM))
    catch
        Base.include(@__MODULE__, joinpath(dirname(@__DIR__), "src", "KinetixSLAM.jl"))
    end
end
using .KinetixSLAM

@testset "KinetixSLAM" begin
    include("test_lie_groups.jl")
    include("test_imu_preint.jl")
    include("test_bundle_adjustment.jl")
    include("test_closed_loop_mpc.jl")
end

end # module
