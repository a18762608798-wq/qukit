module QuKitAerCUDAExt

using CUDA
using QuKitAer: _gate_args, _apply_block!, _trajectory!

check_device() = CUDA.functional() || throw(ArgumentError("CUDA device unavailable"))

function _gate_kernel!(v,u,masks,len)
    i = Int(blockIdx().x-1)*blockDim().x + threadIdx().x-1
    i < len && _apply_block!(v,u,masks,i)
    return
end

function statevector(c,::Type{F}) where F
    v = CUDA.zeros(Complex{F},1 << c.nqubits)
    fill!(view(v,1:1),one(Complex{F}))
    for op in c.ops
        u,masks = _gate_args(op,F,c.nqubits)
        n = length(v) >> length(masks)
        @cuda threads=256 blocks=cld(n,256) _gate_kernel!(v,u,masks,n)
    end
    Array(v)
end

prepare(a,th,ph) = (CuArray(a),CuArray(th),CuArray(ph))

function _sample_kernel!(out,buf,a,th,ph,uniforms,offset)
    t = Int(blockIdx().x-1)*blockDim().x + threadIdx().x
    if t <= length(out)
        row = mod1(t+offset,size(th,1))
        @inbounds out[t] = _trajectory!(buf,t,a,th,ph,uniforms,row,t)
    end
    return
end

function sample_chunk!(dest,device_data,uniforms,offset)
    a,th,ph = device_data
    n = length(dest)
    buf = CuArray{eltype(a)}(undef,n,size(a,1),3)
    out = CuArray{UInt64}(undef,n)
    u = CuArray(uniforms)
    @cuda threads=128 blocks=cld(n,128) _sample_kernel!(out,buf,a,th,ph,u,offset)
    copyto!(dest,Array(out))
end
end
