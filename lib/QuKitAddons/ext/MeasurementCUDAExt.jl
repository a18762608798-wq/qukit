module MeasurementCUDAExt
using CUDA
using QuKitAddons: _shadow_value

is_functional() = CUDA.functional()
check_device() = CUDA.functional() || throw(ArgumentError("CUDA device unavailable"))

function _reduce!(out,d,w,codes,masks)
    j = Int(blockIdx().x)
    tid = Int(threadIdx().x)
    buf = CuStaticSharedArray(Float64,256)
    s = 0.0
    @inbounds for i in tid:256:size(d,1)
        s += _shadow_value(d,w,codes,masks[j],i,j)
    end
    @inbounds buf[tid] = s
    sync_threads()
    for offset in (128,64,32,16,8,4,2,1)
        if tid <= offset
            @inbounds buf[tid] += buf[tid+offset]
        end
        sync_threads()
    end
    if tid==1
        @inbounds out[j] = buf[1]/size(d,1)
    end
    return
end

function reduce_terms(batch,codes,masks)
    isempty(masks) && return Float64[]
    d = CuArray(reshape(batch.directions,size(batch.words,1),:))
    out = CuArray{Float64}(undef,length(masks))
    @cuda threads=256 blocks=length(out) _reduce!(out,d,CuArray(batch.words),CuArray(codes),CuArray(masks))
    Array(out)
end
end
