module ConicQKD

using Hypatia
using LinearAlgebra
using GenericLinearAlgebra

import Hypatia.RealOrComplex
import Hypatia.Optimizer
using Hypatia.Cones
import Hypatia.Cones.Cone

#these functions are imported in order to extend them
import Hypatia.Cones:
    reset_data,
    use_sqrt_hess_oracles,
    setup_extra_data!,
    get_nu,
    set_initial_point!,
    update_feas,
    update_grad,
    update_hess,
    update_hess_aux,
    hess_prod!,
    use_dder3,
    update_dder3_aux,
    dder3,
    pretty_name

#these are just to be used
import Hypatia.Cones:
    svec_side, svec_to_smat!, smat_to_svec!, spectral_outer!, Δ2!, Δ3!, alloc_hess!, symm_kron!, is_feas, use_dual_barrier

import MathOptInterface
const MOI = MathOptInterface
const VAF = MOI.VectorAffineFunction

include("util.jl")
include("epiqkdtri.jl")
include("epirenyiqkdtri.jl")
include("epifastrenyiqkdtri.jl")

"""
    EpiQKDTriCone{T,R}(Gkraus::VecOrMat, Zkraus::Vector, dim::Int; blocks::Vector, use_dual::Bool)

QKD cone with number of real parameters `dim`. The cone is parametrized by the CP maps G and Z, given as vectors of Kraus operators `Gkraus` and `Zkraus`. `blocks` is an optional argument describing the block structure of Z as a vector of ranges. `use_dual` is an optional argument to optimize over the dual cone instead.
"""
struct EpiQKDTriCone{T<:Real,R<:RealOrComplex{T}} <: Hypatia.HypatiaCones{T}
    Gkraus::Vector{<:AbstractMatrix}
    Zkraus::Vector{<:AbstractMatrix}
    dim::Int
    blocks::Vector{UnitRange{Int}}
    use_dual::Bool

    function EpiQKDTriCone{T,R}(
        Gkraus::Vector{<:AbstractMatrix},
        Zkraus::Vector{<:AbstractMatrix},
        dim::Int;
        blocks::Vector{UnitRange{Int}} = [1:size(Zkraus[1], 1)],
        use_dual::Bool = false
    ) where {T<:Real,R<:RealOrComplex{T}}
        new{T,R}(Gkraus, Zkraus, dim, blocks, use_dual)
    end
end
export EpiQKDTriCone

MOI.dimension(cone::EpiQKDTriCone) = cone.dim
MOI.dual_set(cone::EpiQKDTriCone{T,R}) where {T,R} =
    EpiQKDTriCone{T,R}(
        cone.Gkraus,
        cone.Zkraus,
        cone.dim;
        blocks = cone.blocks,
        use_dual = !cone.use_dual
    )
MOI.dual_set_type(T::Type{<:EpiQKDTriCone}) = T

function Hypatia.cone_from_moi(::Type{T}, cone::EpiQKDTriCone{T,R}) where {T<:Real,R<:RealOrComplex{T}}
    return EpiQKDTri{T,R}(cone.Gkraus, cone.Zkraus, cone.dim; blocks = cone.blocks, use_dual = cone.use_dual)
end

Base.copy(cone::EpiQKDTriCone) = cone

"""
    EpiRenyiQKDTriCone{T,R}(Gkraus::VecOrMat, Zkraus::Vector, dim::Int; S::Union{AbstractMatrix,UniformScaling}, blocks::Vector, use_dual::Bool)

Rényi QKD cone with number of real parameters `dim`. The cone is parametrized by the CP maps G and Z, given as vectors of Kraus operators `Gkraus` and `Zkraus`. `S` is the isometry connecting `G` to `Z`, defaults to identity. `blocks` is an optional argument describing the block structure of Z as a vector of ranges. `use_dual` is an optional argument to optimize over the dual cone instead.
"""
struct EpiRenyiQKDTriCone{T<:Real,R<:RealOrComplex{T}} <: Hypatia.HypatiaCones{T}
    α::T
    Gkraus::Vector{<:AbstractMatrix}
    Zkraus::Vector{<:AbstractMatrix}
    dim::Int
    S::Union{AbstractMatrix,UniformScaling}
    blocks::Vector{UnitRange{Int}}
    use_dual::Bool

    function EpiRenyiQKDTriCone{T,R}(
        α::T,
        Gkraus::Vector{<:AbstractMatrix},
        Zkraus::Vector{<:AbstractMatrix},
        dim::Int;
        S::Union{AbstractMatrix,UniformScaling} = I,
        blocks::Vector{UnitRange{Int}} = [1:size(Zkraus[1], 1)],
        use_dual::Bool = false
    ) where {T<:Real,R<:RealOrComplex{T}}
        new{T,R}(α, Gkraus, Zkraus, dim, S, blocks, use_dual)
    end
end
export EpiRenyiQKDTriCone

MOI.dimension(cone::EpiRenyiQKDTriCone) = cone.dim
MOI.dual_set(cone::EpiRenyiQKDTriCone{T,R}) where {T,R} =
    EpiRenyiQKDTriCone{T,R}(
        cone.α,
        cone.Gkraus,
        cone.Zkraus,
        cone.dim;
        S = cone.S,
        blocks = cone.blocks,
        use_dual = !cone.use_dual
    )
MOI.dual_set_type(T::Type{<:EpiRenyiQKDTriCone}) = T

function Hypatia.cone_from_moi(::Type{T}, cone::EpiRenyiQKDTriCone{T,R}) where {T<:Real,R<:RealOrComplex{T}}
    return EpiRenyiQKDTri{T,R}(
        cone.α,
        cone.Gkraus,
        cone.Zkraus,
        cone.dim;
        S = cone.S,
        blocks = cone.blocks,
        use_dual = cone.use_dual
    )
end

Base.copy(cone::EpiRenyiQKDTriCone) = cone

"""
    EpiFastRenyiQKDTriCone{T,R}(Gkraus::VecOrMat, Zkraus::Vector, dim::Int; S::Union{AbstractMatrix,UniformScaling}, blocks::Vector, use_dual::Bool)

Fast Rényi QKD cone with number of real parameters `dim`. The cone is parametrized by the CP maps G and Z, given as vectors of Kraus operators `Gkraus` and `Zkraus`. `S` is the isometry connecting `G` to `Z`, defaults to identity. `blocks` is an optional argument describing the block structure of Z as a vector of ranges. `use_dual` is an optional argument to optimize over the dual cone instead.
"""
struct EpiFastRenyiQKDTriCone{T<:Real,R<:RealOrComplex{T}} <: Hypatia.HypatiaCones{T}
    α::T
    Gkraus::Vector{<:AbstractMatrix}
    Zkraus::Vector{<:AbstractMatrix}
    dim::Int
    S::Union{AbstractMatrix,UniformScaling}
    blocks::Vector{UnitRange{Int}}
    use_dual::Bool

    function EpiFastRenyiQKDTriCone{T,R}(
        α::T,
        Gkraus::Vector{<:AbstractMatrix},
        Zkraus::Vector{<:AbstractMatrix},
        dim::Int;
        S::Union{AbstractMatrix,UniformScaling} = I,
        blocks::Vector{UnitRange{Int}} = [1:size(Zkraus[1], 1)],
        use_dual::Bool = false
    ) where {T<:Real,R<:RealOrComplex{T}}
        new{T,R}(α, Gkraus, Zkraus, dim, S, blocks, use_dual)
    end
end
export EpiFastRenyiQKDTriCone

MOI.dimension(cone::EpiFastRenyiQKDTriCone) = cone.dim
MOI.dual_set(cone::EpiFastRenyiQKDTriCone{T,R}) where {T,R} =
    EpiFastRenyiQKDTriCone{T,R}(
        cone.α,
        cone.Gkraus,
        cone.Zkraus,
        cone.dim;
        S = cone.S,
        blocks = cone.blocks,
        use_dual = !cone.use_dual
    )
MOI.dual_set_type(T::Type{<:EpiFastRenyiQKDTriCone}) = T

function Hypatia.cone_from_moi(::Type{T}, cone::EpiFastRenyiQKDTriCone{T,R}) where {T<:Real,R<:RealOrComplex{T}}
    return EpiFastRenyiQKDTri{T,R}(
        cone.α,
        cone.Gkraus,
        cone.Zkraus,
        cone.dim;
        S = cone.S,
        blocks = cone.blocks,
        use_dual = cone.use_dual
    )
end

Base.copy(cone::EpiFastRenyiQKDTriCone) = cone

end # module ConicQKD
