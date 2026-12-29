module QuKitAerCUDAExt

using CUDA
using QuKitAer: SMatrix, _gate_args, _apply_block!, _trajectory!, _fuse_ops

check_device() = CUDA.functional() || throw(ArgumentError("CUDA device unavailable"))

function _gate_kernel!(v,u,masks,len)
    i = Int(blockIdx().x-1)*blockDim().x + threadIdx().x-1
    i < len && _apply_block!(v,u,masks,i)
    return
end

function statevector(c,::Type{F}) where F
    nq = c.nqubits
    v = CUDA.zeros(Complex{F},1 << nq)
    fill!(view(v,1:1),one(Complex{F}))
    if nq >= 2 && length(c.ops) >= 4
        for blk in _fuse_ops(c.ops, F, 2)
            if length(blk.qubits) == 1
                u = SMatrix{2,2,Complex{F}}(blk.matrix)
                masks = (1 << (nq - blk.qubits[1]),)
            else
                u = SMatrix{4,4,Complex{F}}(blk.matrix)
                masks = (1 << (nq - blk.qubits[1]), 1 << (nq - blk.qubits[2]))
            end
            n = length(v) >> length(masks)
            @cuda threads=256 blocks=cld(n,256) _gate_kernel!(v,u,masks,n)
        end
    else
        for op in c.ops
            u,masks = _gate_args(op,F,nq)
            n = length(v) >> length(masks)
            @cuda threads=256 blocks=cld(n,256) _gate_kernel!(v,u,masks,n)
        end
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
