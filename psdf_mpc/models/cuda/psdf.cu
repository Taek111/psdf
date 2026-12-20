// One CUDA extension for tensor batches and the MPC request loop.
// Both use the same per-pose distance, witness, gradient and tie reduction.
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/numpy.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {
constexpr unsigned FULL = 0xffffffffu;
constexpr int THREADS = 128;

template<class T> struct XY { T x, y; };
template<class T> struct Result { T distance, x, y, yaw; };

template<class T> __device__ XY<T> sub(XY<T> a, XY<T> b) { return {a.x-b.x, a.y-b.y}; }
template<class T> __device__ XY<T> mul(T k, XY<T> v) { return {k*v.x, k*v.y}; }
template<class T> __device__ T dot(XY<T> a, XY<T> b) { return a.x*b.x + a.y*b.y; }
template<class T> __device__ T cross(XY<T> a, XY<T> b) { return a.x*b.y - a.y*b.x; }
template<class T> __device__ XY<T> local(XY<T> p, T c, T s) {
    // Match the order of the two-term products in the reference torch.bmm.
    return {fma(s, p.y, c*p.x), fma(c, p.y, -s*p.x)};
}
template<int W, class T> __device__ XY<T> broadcast(XY<T> v, int i) {
    return {__shfl_sync(FULL, v.x, i, W), __shfl_sync(FULL, v.y, i, W)};
}

// Sum gradients for tied obstacle minima. The comparison key is -distance.
template<class T> struct Best {
    T key = -std::numeric_limits<T>::infinity();
    XY<T> xy = {0,0};
    T yaw = 0, count = 0;

    __device__ void add(T k, XY<T> v, T a, T votes=T(1)) {
        if (k > key) {
            key = k; xy = v; yaw = a; count = votes;
        } else if (k == key) {
            xy.x += v.x; xy.y += v.y; yaw += a; count += votes;
        }
    }
    template<int W> __device__ void reduce() {
        #pragma unroll
        for (int offset = W/2; offset; offset /= 2) {
            T k = __shfl_xor_sync(FULL, key, offset, W);
            XY<T> v = {__shfl_xor_sync(FULL, xy.x, offset, W),
                       __shfl_xor_sync(FULL, xy.y, offset, W)};
            T a = __shfl_xor_sync(FULL, yaw, offset, W);
            T n = __shfl_xor_sync(FULL, count, offset, W);
            add(k, v, a, n);
        }
    }
};

// For separated convex sets every closest pair has the same residual.
// The endpoints of the set of closest witnesses occur in the two pools
// of vertex/segment candidates. Keep both yaw extrema, independent of
// how often an endpoint occurs. The common scale 1/d is applied at the end.
template<class T> struct Nearest {
    T key = -std::numeric_limits<T>::infinity();
    XY<T> xy = {0,0};
    T lo=0, hi=0;
    __device__ void add(T k, XY<T> r, T l, T h) {
        if (k>key) { key=k; xy=r; lo=l; hi=h; }
        else if (k==key) { lo=fmin(lo,l); hi=fmax(hi,h); }
    }
    template<int W> __device__ void reduce() {
        #pragma unroll
        for (int step=W/2; step; step/=2) {
            T k=__shfl_xor_sync(FULL,key,step,W);
            XY<T> v={__shfl_xor_sync(FULL,xy.x,step,W),
                     __shfl_xor_sync(FULL,xy.y,step,W)};
            T l=__shfl_xor_sync(FULL,lo,step,W), h=__shfl_xor_sync(FULL,hi,step,W);
            add(k,v,l,h);
        }
    }
};

template<class T>
__device__ void segment(Nearest<T>& best, XY<T> p, XY<T> a, XY<T> b,
                        T length, XY<T> normal, T sign) {
    XY<T> rel = sub(p,a);
    T along = cross(rel, normal);
    XY<T> r = along > 0 ? sub(p,b) : rel;
    if (along > 0 && along < length) r = mul(dot(rel,normal),normal);
    XY<T> grad = mul(sign, r);
    T mom = cross(p,grad);
    best.add(-dot(r,r), grad, mom, mom);
}

template<class T> __device__ T proj(XY<T> p, XY<T> n) {
    return fma(p.y,n.y,p.x*n.x);
}

template<class T> struct Interval {
    T lo = std::numeric_limits<T>::infinity(), hi = -std::numeric_limits<T>::infinity();
    __device__ void include(XY<T> p, XY<T> n) {
        T m=cross(p,n);
        lo=fmin(lo,m);
        hi=fmax(hi,m);
    }
    template<int W> __device__ void reduce() {
        #pragma unroll
        for (int s=W/2; s; s/=2) {
            lo=fmin(lo,__shfl_xor_sync(FULL,lo,s,W));
            hi=fmax(hi,__shfl_xor_sync(FULL,hi,s,W));
        }
    }
};

template<class T>
__device__ T contact_moment(Interval<T> R, Interval<T> O, T limit, T gap) {
    T L=fmax(R.lo,O.lo), U=fmin(R.hi,O.hi);
    T tol=T(16)*std::numeric_limits<T>::epsilon()*(fabs(L)+fabs(U)+fabs(limit)+fabs(gap));
    return isfinite(L)&&isfinite(U)&&L<=U+tol ? T(.5)*L+T(.5)*U
                                              : std::numeric_limits<T>::quiet_NaN();
}

// Near-parallel support faces may lose an endpoint to projection roundoff.
// Use the wider face only if the exact witness intervals failed to meet.
template<class T>
__device__ void include_nearby(Interval<T>& face, XY<T> p, XY<T> n, T limit, T gap) {
    const T tol=T(16)*std::numeric_limits<T>::epsilon()*
                (fabs(p.x*n.x)+fabs(p.y*n.y)+fabs(limit)+fabs(gap));
    if (fabs(dot(p,n)-limit)<=tol) face.include(p,n);
}

// Visit distinct winning directions only. Every lane participates in
// shuffles and ballots, including padded tiles and already completed tiles.
template<int W, class T>
__device__ Result<T> matched(T gap,T kgR,T kgO,XY<T> nr,XY<T> no,
                             T oppMax,T oppMin,XY<T> a,XY<T> b,bool ok,const XY<T>* V) {
    int lane=threadIdx.x%W, shift=(threadIdx.x%32)-lane;
    unsigned tile=((1u<<W)-1u)<<shift;
    bool valid=isfinite(gap) && gap<=0;
    unsigned rm=__ballot_sync(FULL,valid && kgR==gap)&tile;
    unsigned om=__ballot_sync(FULL,valid && kgO==gap)&tile;
    T x=0,y=0,yaw=0,count=0;
    while (__any_sync(FULL,(rm|om)!=0)) {
        bool live=(rm|om)!=0;
        int j=live?__ffs(rm?rm:om)-1-shift:0;
        XY<T> g=broadcast<W>(rm?nr:no,j);
        T limit=__shfl_sync(FULL,rm?oppMax:oppMin,j,W);
        unsigned rf=rm&__ballot_sync(FULL,nr.x==g.x && nr.y==g.y);
        unsigned of=om&__ballot_sync(FULL,no.x==g.x && no.y==g.y);
        unsigned bit=1u<<(shift+lane);
        // Generating edges contribute both endpoints. On the opposite
        // polygon, use exactly the same projection as in the gap test.
        Interval<T> R,O;
        if (lane<4) {
            if (rf&bit) {
                R.include(V[lane],g);
                R.include(V[(lane+1)%4],g);
            } else if (!rf && proj(V[lane],g)==limit) R.include(V[lane],g);
        }
        if (of&bit) {
            O.include(a,g); O.include(b,g);
        } else if (!of && ok) {
            if (proj(a,g)==limit) O.include(a,g);
            if (proj(b,g)==limit) O.include(b,g);
        }
        R.template reduce<W>();
        O.template reduce<W>();
        T moment=contact_moment(R,O,limit,gap);
        const bool retry=live && !isfinite(moment);
        if (__any_sync(FULL,retry)) {
            if (retry && !rf && lane<4) include_nearby(R,V[lane],g,limit,gap);
            if (retry && !of && ok) {
                include_nearby(O,a,g,limit,gap);
                include_nearby(O,b,g,limit,gap);
            }
            R.template reduce<W>();
            O.template reduce<W>();
            if (retry) moment=contact_moment(R,O,limit,gap);
        }
        if (live) {
            x+=g.x; y+=g.y; yaw+=moment; count+=1;
        }
        rm&=~rf; om&=~of;
    }
    T w=count>0?T(1)/count:T(0);
    return {gap,x*w,y*w,yaw*w};
}

template<class T>
__device__ Result<T> pair_result(T gap, const Nearest<T>& closest, Result<T> sat) {
    if (!isfinite(gap)) return {std::numeric_limits<T>::infinity(),0,0,0};
    if (gap<=0) return sat;
    T d=sqrt(-closest.key), inv=d>0?T(1)/d:T(0);
    return {d,closest.xy.x*inv,closest.xy.y*inv,
            (T(.5)*closest.lo+T(.5)*closest.hi)*inv};
}

// Register-only specialization for a quadrilateral and at most W obstacle edges.
template<int W, class T>
__device__ __forceinline__ void evaluate_quad(
    int tid,
    const XY<T>* A, const XY<T>* B, const bool* valid, const T* pose,
    const XY<T>* V, const XY<T>* N, const T* lengths, const T* poly_min, const T* poly_max,
    int clusters, int edges, Result<T>* pairs) {
    // A tile of W neighboring threads handles one pair. Keep the final padded
    // tile live for full-warp shuffles but never read or write out of bounds.
    int lane = tid % W, pair = tid / W;
    int cluster = pair < clusters ? pair : 0;
    T c = cos(pose[2]), s = sin(pose[2]);
    XY<T> origin = {pose[0],pose[1]};
    int idx = cluster*edges + lane;
    bool ok = lane < edges && valid[idx];
    XY<T> zero = {0,0};
    XY<T> aw = ok ? A[idx] : zero, bw = ok ? B[idx] : zero;
    XY<T> e = sub(bw,aw);
    T len = ok ? hypot(e.x,e.y) : T(-1);
    XY<T> n = len > 0 ? local(XY<T>{-e.y/len,e.x/len},c,s) : zero;
    XY<T> a = local(sub(aw,origin),c,s), b = local(sub(bw,origin),c,s);

    // Each lane owns an obstacle edge. The first four lanes also own a
    // robot vertex and the SAT axis of its outgoing edge.
    int r = lane % 4;
    XY<T> v = V[r], axis = N[r];
    Nearest<T> closest;
    const T inf=std::numeric_limits<T>::infinity();
    T omin=inf,omax=-inf,oppMax=-inf;
    #pragma unroll 1
    for (int j=0; j<W; ++j) {
        XY<T> p = broadcast<W>(a,j);
        XY<T> q = broadcast<W>(b,j);
        XY<T> nj = broadcast<W>(n,j);
        T lj = __shfl_sync(FULL,len,j,W);
        if (lj>=0) {
            T vproj=dot(p,n);
            omin=fmin(omin,vproj);
            omax=fmax(omax,vproj);
            if (lane<4) {
                segment(closest,v,p,q,lj,nj,T(1));
                oppMax=fmax(oppMax,fmax(proj(p,axis),proj(q,axis)));
            }
        }
    }
    // A CCW footprint edge has inward normal axis. For the obstacle
    // take the outward direction of the actual generating edge.
    T kgR=lane<4 && lengths[r]>0 ? poly_min[r]-oppMax : -inf;
    T own=dot(a,n);
    bool flip=own-omin<omax-own;
    XY<T> no=flip?mul(T(-1),n):n;
    T oppMin=inf;
    if (ok) {
        #pragma unroll
        for (int j=0; j<4; ++j) {
            XY<T> start=V[j], end=V[(j+1)%4];
            segment(closest,a,start,end,lengths[j],N[j],T(-1));
            segment(closest,b,start,end,lengths[j],N[j],T(-1));
            oppMin=fmin(oppMin,proj(start,no));
        }
    }
    T kgO=len>0?oppMin-(flip?-omin:omax):-inf;
    T gap=fmax(kgR,kgO);
    #pragma unroll
    for (int s2=W/2; s2; s2/=2)
        gap=fmax(gap,__shfl_xor_sync(FULL,gap,s2,W));
    closest.template reduce<W>();
    Result<T> sat={gap,0,0,0};
    if (__any_sync(FULL,isfinite(gap) && gap<=0))
        sat=matched<W>(gap,kgR,kgO,axis,no,oppMax,oppMin,a,b,ok,V);
    if (lane!=0 || pair>=clusters) return;
    pairs[pair]=pair_result(gap,closest,sat);
}

template<class T>
__device__ __forceinline__ void reduce_pairs(
    const Result<T>* pairs, const T* pose, int clusters, T* distance, T* gradient) {
    int tid = threadIdx.x;
    Best<T> best;
    for (int k=tid; tid<THREADS && k<clusters; k+=THREADS) {
        Result<T> item = pairs[k];
        if (isfinite(item.distance))
            best.add(-item.distance, {item.x,item.y}, item.yaw);
    }
    best.template reduce<32>();
    // Store plain scalars, so shared memory needs no dynamic initialization.
    __shared__ T partial[THREADS/32][5];
    // The block may have extra lanes for the pairwise pass. All lanes
    // must reach the barrier but only the first THREADS can write partials.
    if (tid < THREADS && tid%32 == 0) {
        T* dst = partial[tid/32];
        dst[0]=best.key; dst[1]=best.xy.x; dst[2]=best.xy.y;
        dst[3]=best.yaw; dst[4]=best.count;
    }
    __syncthreads();
    if (tid >= 32) return;
    Best<T> acc;
    if (tid < THREADS/32) {
        const T* p = partial[tid];
        acc.add(p[0],{p[1],p[2]},p[3],p[4]);
    }
    acc.template reduce<32>();
    if (tid != 0) return;
    T w = acc.count > 0 ? T(1)/acc.count : T(0);
    T c = cos(pose[2]), s = sin(pose[2]);
    XY<T> world = local(mul(w,acc.xy),c,-s);
    distance[0] = acc.count > 0 ? -acc.key : T(1e6);
    gradient[0] = world.x;
    gradient[1] = world.y;
    gradient[2] = w*acc.yaw;
}

using at::Tensor;

// Scene tensors are ordered as A, B, mask, vertices, normals, lengths, lo, hi.
using Buffers = std::array<Tensor, 8>;

template<class T> struct Endpoints { XY<T> a, b; };
template<class T> struct Axis { XY<T> n; T gap, limit; };

template<class T> struct Scene {
    const XY<T> *a, *b;
    const bool *mask;
    const XY<T> *vertices, *normals;
    const T *lengths, *lo, *hi;
    int clusters, edges, vertex_count;

    int tile_width() const {
        if (vertex_count != 4 || edges > 16) return 32;
        return edges <= 4 ? 4 : 16;
    }

    // A general warp reuses its transformed edges and both SAT pools across
    // obstacles. Small quadrilaterals hold all of these values in registers.
    __host__ __device__ size_t warp_bytes() const {
        return sizeof(Endpoints<T>)*edges + sizeof(Axis<T>)*(vertex_count+edges);
    }

    __host__ __device__ size_t workspace_bytes(int width, int threads) const {
        int warps = clusters < threads/32 ? clusters : threads/32;
        return sizeof(Result<T>)*clusters + (width == 32 ? warps*warp_bytes() : 0);
    }
};

template<class T> struct Support {
    Interval<T> exact, nearby;

    __device__ void include(XY<T> p, const Axis<T>& axis) {
        if (dot(p,axis.n)==axis.limit) exact.include(p,axis.n);
        include_nearby(nearby,p,axis.n,axis.limit,axis.gap);
    }
};

// Each distinct winning direction gets one vote, even when its generating
// edges span several iterations or belong to both polygons.
template<class T>
__device__ Result<T> matched_polygon(T gap, const Axis<T>* axes, const XY<T>* V,
                                     int R, const Endpoints<T>* obs, int E, const bool* valid) {
    Best<T> votes;
    for (int i=threadIdx.x%32; i<R+E; i+=32) {
        const Axis<T> winner=axes[i];
        if (winner.gap!=gap) continue;
        const XY<T> g=winner.n;
        Interval<T> robot, obstacle;
        Support<T> support;
        bool duplicate=false;
        for (int j=0; j<R+E; ++j) {
            if (j>=R && !valid[j-R]) continue;
            const Axis<T> other=axes[j];
            const bool owner=other.gap==gap && other.n.x==g.x && other.n.y==g.y;
            if (owner && j<i) { duplicate=true; break; }
            const auto edge = j<R ? Endpoints<T>{V[j], V[j+1==R ? 0 : j+1]} : obs[j-R];
            if (owner) {
                auto& face = j<R ? robot : obstacle;
                face.include(edge.a,g);
                face.include(edge.b,g);
            } else if ((i<R)!=(j<R)) {
                support.include(edge.a,winner);
                if (j>=R) support.include(edge.b,winner);
            }
        }
        if (duplicate) continue;
        // A generating face takes precedence over rounded support projections.
        const bool needR=robot.lo>robot.hi, needO=obstacle.lo>obstacle.hi;
        T moment=contact_moment(needR ? support.exact : robot, needO ? support.exact : obstacle,
                                winner.limit,gap);
        // Nearly parallel faces can lose one endpoint to roundoff. Only
        // widen the opposite support if the exact intervals failed to meet.
        if (!isfinite(moment))
            moment=contact_moment(needR ? support.nearby : robot, needO ? support.nearby : obstacle,
                                  winner.limit,gap);
        votes.add(gap,g,moment);
    }
    votes.template reduce<32>();
    const T w=T(1)/votes.count;
    return {gap,votes.xy.x*w,votes.xy.y*w,votes.yaw*w};
}

// One warp handles a complete polygon pair. Stride over both polygons so
// that neither the number of vertices nor the number of edges is a tile size.
template<class T>
__device__ void evaluate_polygon(const Scene<T>& scene, const T* pose, int pair,
                                Result<T>* pairs, unsigned char* workspace) {
    if (pair>=scene.clusters) return;
    const int lane=threadIdx.x%32, R=scene.vertex_count, E=scene.edges;
    const size_t base=size_t(pair)*E;
    const bool* valid=scene.mask+base;
    const auto* V=scene.vertices;
    const T c=cos(pose[2]), s=sin(pose[2]), inf=std::numeric_limits<T>::infinity();
    const XY<T> origin={pose[0],pose[1]};
    auto* obs=reinterpret_cast<Endpoints<T>*>(workspace+(threadIdx.x/32)*scene.warp_bytes());
    auto* axes=reinterpret_cast<Axis<T>*>(obs+E);
    for (int i=lane; i<E; i+=32) {
        if (valid[i]) obs[i]={local(sub(scene.a[base+i],origin),c,s),
                              local(sub(scene.b[base+i],origin),c,s)};
    }
    __syncwarp();

    // Keep separate multiply/add rounding for SAT projections, as in
    // PSDFTorch._dot. A one-ulp difference can change the set of tied axes.
    T gap=-inf;
    Nearest<T> closest;
    for (int i=lane; i<E; i+=32) {
        if (!valid[i]) {
            axes[R+i]={{0,0},-inf,0};
            continue;
        }
        const auto [a,b]=obs[i];
        const XY<T> e=sub(scene.b[base+i],scene.a[base+i]);
        const T len=hypot(e.x,e.y);
        const XY<T> n=len>0 ? local(XY<T>{-e.y/len,e.x/len},c,s) : XY<T>{0,0};
        T low=inf, high=-inf;
        for (int j=0; j<E; ++j) {
            if (!valid[j]) continue;
            const T value=dot(obs[j].a,n);
            low=fmin(low,value);
            high=fmax(high,value);
        }
        const T own=dot(a,n);
        const bool flip=own-low<high-own;
        const XY<T> outward=flip ? mul(T(-1),n) : n;
        T oppMin=inf;
        for (int r=0; r<R; ++r) {
            const XY<T> v=V[r], end=V[r+1==R ? 0 : r+1];
            segment(closest,v,a,b,len,n,T(1));
            segment(closest,a,v,end,scene.lengths[r],scene.normals[r],T(-1));
            segment(closest,b,v,end,scene.lengths[r],scene.normals[r],T(-1));
            oppMin=fmin(oppMin,dot(v,outward));
        }
        const T value=len>0 ? oppMin-(flip ? -low : high) : -inf;
        axes[R+i]={outward,value,oppMin};
        gap=fmax(gap,value);
    }
    for (int r=lane; r<R; r+=32) {
        const XY<T> n=scene.normals[r];
        T oppMax=-inf;
        for (int i=0; i<E; ++i) {
            if (valid[i]) oppMax=fmax(oppMax,fmax(dot(obs[i].a,n),dot(obs[i].b,n)));
        }
        const T value=scene.lengths[r]>0 ? scene.lo[r]-oppMax : -inf;
        axes[r]={n,value,oppMax};
        gap=fmax(gap,value);
    }
    __syncwarp();
    for (int step=16; step; step/=2) gap=fmax(gap,__shfl_xor_sync(FULL,gap,step));
    closest.template reduce<32>();
    Result<T> sat={gap,0,0,0};
    if (isfinite(gap) && gap<=0) sat=matched_polygon(gap,axes,V,R,obs,E,valid);
    if (lane==0) pairs[pair]=pair_result(gap,closest,sat);
    __syncwarp();  // All readers must finish before this warp reuses its workspace.
}

template<class T>
Scene<T> scene_from(const Buffers& buffers) {
    const auto& [A, B, mask, V, N, lengths, lo, hi] = buffers;
    TORCH_CHECK(A.is_cuda() && A.dim()==3 && A.size(2)==2 && A.size(0)>0 &&
                A.size(0)<INT_MAX/32 && A.size(1)>0 &&
                B.sizes()==A.sizes(), "Expected (K,E,2) CUDA edges");
    TORCH_CHECK(mask.device()==A.device() && mask.is_contiguous() &&
                mask.scalar_type()==at::kBool && mask.sizes()==A.sizes().slice(0,2), "Invalid mask");
    TORCH_CHECK(V.dim()==2 && V.size(0)>=3 && V.size(1)==2 && N.sizes()==V.sizes() &&
                lengths.numel()==V.size(0) && lo.numel()==V.size(0) && hi.numel()==V.size(0),
                "Expected a footprint with at least three vertices and matching edge data");
    TORCH_CHECK(A.size(1)<=INT_MAX-32-V.size(0), "Too many polygon edges for 32-bit indexing");
    for (auto arg : {&A,&B,&V,&N,&lengths,&lo,&hi}) {
        TORCH_CHECK(arg->device()==A.device() && arg->is_contiguous() &&
                    arg->scalar_type()==A.scalar_type(), "Expected matching contiguous inputs");
    }
    return {reinterpret_cast<const XY<T>*>(A.data_ptr<T>()),
            reinterpret_cast<const XY<T>*>(B.data_ptr<T>()), mask.data_ptr<bool>(),
            reinterpret_cast<const XY<T>*>(V.data_ptr<T>()),
            reinterpret_cast<const XY<T>*>(N.data_ptr<T>()),
            lengths.data_ptr<T>(), lo.data_ptr<T>(), hi.data_ptr<T>(),
            int(A.size(0)), int(A.size(1)), int(V.size(0))};
}

int block_size(int clusters, int width) {
    // Whole warps, with at least THREADS lanes for the final reduction.
    return std::clamp(((clusters * width + 31) / 32) * 32, THREADS, 256);
}

template<class Kernel>
bool supports_launch(Kernel kernel, size_t bytes, int min_ptx = 0) {
    cudaFuncAttributes attrs;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
    return attrs.ptxVersion >= min_ptx && bytes <= size_t(attrs.maxDynamicSharedSizeBytes);
}

// One block per pose. Even the last partial tile needs every shuffle lane.
// Retain the obstacle order across passes so ties reduce identically.
template<int W, class T>
__device__ __forceinline__ void evaluate_pose(Scene<T> scene, const T* pose,
                                              T* distance, T* gradient, unsigned char* scratch) {
    extern __shared__ __align__(16) unsigned char storage[];
    auto* pairs = reinterpret_cast<Result<T>*>(scratch ? scratch : storage);
    for (int base = 0; base < scene.clusters; base += blockDim.x/W) {
        if constexpr (W==32) {
            evaluate_polygon(scene, pose, base + threadIdx.x/32, pairs,
                             reinterpret_cast<unsigned char*>(pairs+scene.clusters));
        } else {
            evaluate_quad<W,T>(base*W + threadIdx.x, scene.a, scene.b, scene.mask, pose,
                               scene.vertices, scene.normals, scene.lengths,
                               scene.lo, scene.hi, scene.clusters, scene.edges, pairs);
        }
    }
    __syncthreads();
    reduce_pairs(pairs, pose, scene.clusters, distance, gradient);
}

// Direct tensor queries, including CUDA Graph replay for changing maps.
template<int W, class T>
__global__ void batch_query(Scene<T> scene, const T* poses, T* d, T* g, unsigned char* scratch) {
    const int row = blockIdx.x;
    evaluate_pose<W,T>(scene, poses + 3*row, d + row, g + 3*row,
                       scratch ? scratch + row*scene.workspace_bytes(W,blockDim.x) : nullptr);
}

template<class T>
void launch(const Buffers& buffers, const Tensor& poses, Tensor& d, Tensor& g) {
    auto scene = scene_from<T>(buffers);
    const int width = scene.tile_width();
    auto kernel = width == 4 ? batch_query<4,T> :
                  width == 16 ? batch_query<16,T> : batch_query<32,T>;
    const int rows = poses.size(0);
    const int threads = block_size(scene.clusters, width);
    size_t bytes = scene.workspace_bytes(width,threads);
    // Oversized scenes use the same fused computation with device scratch.
    Tensor workspace;
    unsigned char* scratch = nullptr;
    if (!supports_launch(kernel, bytes)) {
        workspace = at::empty({rows, int64_t(bytes)}, poses.options().dtype(at::kByte));
        scratch = workspace.data_ptr<uint8_t>();
        bytes = 0;
    }
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    kernel<<<rows, threads, bytes, stream>>>(scene, poses.data_ptr<T>(), d.data_ptr<T>(),
                                            g.data_ptr<T>(), scratch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::tuple<Tensor,Tensor> evaluate(
    const Tensor& A, const Tensor& B, const Tensor& mask, const Tensor& poses,
    const Tensor& V, const Tensor& N, const Tensor& lengths,
    const Tensor& poly_min, const Tensor& poly_max) {
    TORCH_CHECK(A.is_cuda() && A.dim()==3 && poses.dim()==2 && poses.size(1)==3 &&
                poses.size(0)>0 && poses.size(0)*A.size(0)<INT_MAX/32 &&
                poses.device()==A.device() && poses.is_contiguous() &&
                poses.scalar_type()==A.scalar_type(), "Invalid CUDA pose batch");
    const c10::cuda::CUDAGuard guard(A.device());
    auto d = at::empty({poses.size(0)},A.options());
    auto g = at::empty({poses.size(0),3},A.options());
    Buffers scene{A, B, mask, V, N, lengths, poly_min, poly_max};
    if (A.scalar_type()==at::kFloat) launch<float>(scene, poses, d, g);
    else {
        TORCH_CHECK(A.scalar_type()==at::kDouble, "Expected float32 or float64");
        launch<double>(scene, poses, d, g);
    }
    return {d,g};
}

#if defined(__linux__)
// Static MPC reuses the same scene and communicates through pinned memory.
// Only scheduling and input/output packing differ from a tensor batch.
constexpr int Rows = 15;  // One block per future pose, stages 1 through N.
constexpr unsigned MaxRequests = 64;
constexpr unsigned Stop = ~0u;
constexpr unsigned long long LifetimeNs = 120000000ULL;

// CPU owns ready, block i owns done[i] and expired[i]. Aligned, single-writer
// sequence numbers publish the corresponding data across the PCIe boundary.
struct Mailbox {
    alignas(64) unsigned ready;
    alignas(64) unsigned done[Rows];
    alignas(64) unsigned expired[Rows];
};

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
__device__ unsigned read_request(unsigned* p) {
    unsigned value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
    return value;
}

__device__ void publish(unsigned* p, unsigned value) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(value) : "memory");
}

__device__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

#endif

template<int W>
__global__ void serve(Scene<float> scene, const volatile float* inputs, float* outputs, Mailbox* box) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    __shared__ float pose[3];
    __shared__ unsigned next;
    const int lane = threadIdx.x, row = blockIdx.x;
    const auto started = now_ns();
    unsigned last = 0;
    while (last < MaxRequests) {
        if (lane == 0) {
            unsigned request;
            while ((request = read_request(&box->ready)) == last) {
                if (now_ns() - started > LifetimeNs) {
                    publish(&box->expired[row], 1);
                    request = Stop;
                    break;
                }
                __nanosleep(10000);
            }
            next = request;
        }
        __syncthreads();
        if (next == Stop) return;
        last = next;
        if (lane < 3) pose[lane] = inputs[row * 3 + lane];
        __syncthreads();
        float* out = outputs + 7 * row;
        if (lane == 0) {
            out[0] = pose[0];
            out[1] = pose[1];
            out[2] = pose[2];
        }
        evaluate_pose<W,float>(scene, pose, out + 3, out + 4, nullptr);
        __syncthreads();
        if (lane == 0) {
            __threadfence_system();
            publish(&box->done[row], last);
        }
        __syncthreads();
    }
#endif
}

struct Engine {
    Buffers buffers;  // The captured graph references these allocations.
    bool pending = false;
    cudaStream_t stream = nullptr;
    cudaGraphExec_t graph = nullptr;
    float *in = nullptr, *out = nullptr;
    Mailbox* box = nullptr;
    unsigned seq = 0;

    void signal(unsigned value) {
        __atomic_store_n(&box->ready, value, __ATOMIC_RELEASE);
    }

    void restart() {
        const c10::cuda::CUDAGuard guard(buffers[0].device());
        signal(Stop);
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memset(box, 0, sizeof(Mailbox));
        seq = 0;
        C10_CUDA_CHECK(cudaGraphLaunch(graph, stream));
        auto status = cudaStreamQuery(stream);
        if (status != cudaErrorNotReady) C10_CUDA_CHECK(status);
    }

    void submit() {
        bool launch = seq == 0 || seq >= MaxRequests;
        for (auto& flag : box->expired)
            if (!launch && __atomic_load_n(&flag, __ATOMIC_ACQUIRE)) launch = true;
        if (launch) restart();
        signal(++seq);
    }

    void wait() {
        using namespace std::chrono;
        // A block can expire between the CPU's last check and publication.
        // Quiesce the entire grid before replaying the same pinned input.
        for (int attempt = 0; attempt < 3; ++attempt) {
            auto deadline = steady_clock::now() + milliseconds(8);
            bool retry = false;
            for (int i = 0; i < Rows && !retry; ++i) {
                while (__atomic_load_n(&box->done[i], __ATOMIC_ACQUIRE) != seq) {
                    if (__atomic_load_n(&box->expired[i], __ATOMIC_ACQUIRE) ||
                        steady_clock::now() > deadline) {
                        retry = true;
                        break;
                    }
#if defined(__x86_64__)
                    _mm_pause();
#endif
                }
            }
            if (!retry) return;
            if (attempt == 2) break;
            restart();
            signal(++seq);
        }
        PyErr_SetString(PyExc_TimeoutError, "Persistent PSDF horizon did not complete after three attempts");
        throw py::error_already_set();
    }

    void start(py::array_t<double, py::array::c_style> poses) {
        TORCH_CHECK(!pending, "Previous PSDF request is still in flight");
        if (poses.ndim()!=2 || poses.shape(0)!=Rows || poses.shape(1)!=3)
            throw py::value_error("Expected a 15 x 3 MPC horizon");
        const double* data = poses.data();
        for (int j = 0; j < Rows * 3; ++j) {
            float value = static_cast<float>(data[j]);
            if (!std::isfinite(value)) throw py::value_error("pose values must be finite in FP32");
            in[j] = value;
        }
        submit();
        pending = true;
    }

    py::array_t<double> finish() {
        TORCH_CHECK(pending, "No persistent PSDF query is in flight");
        wait();
        pending = false;
        py::array_t<double> result({Rows, 7});
        double* data = result.mutable_data();
        for (int j = 0; j < Rows * 7; ++j) {
            if (!std::isfinite(out[j])) throw py::value_error("model phi and gradient outputs must be finite");
            data[j] = out[j];
        }
        return result;
    }

    ~Engine() {
        if (box) signal(Stop);
        if (stream) cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        if (box) cudaFreeHost(box);
        if (in) cudaFreeHost(in);
        if (out) cudaFreeHost(out);
    }
};

std::unique_ptr<Engine> create_mpc(const Buffers& buffers) {
    auto scene = scene_from<float>(buffers);
    const c10::cuda::CUDAGuard guard(buffers[0].device());
    const int width = scene.tile_width();
    auto kernel = width == 4 ? serve<4> : width == 16 ? serve<16> : serve<32>;
    const int block = block_size(scene.clusters, width);
    const size_t scratch = scene.workspace_bytes(width,block);
    // The binary may have been compiled for an older virtual architecture
    // even if the physical GPU supports system-scope acquire/release.
    if (!supports_launch(kernel, scratch, 70)) return nullptr;
    auto h = std::make_unique<Engine>();
    h->buffers = buffers;
    C10_CUDA_CHECK(cudaStreamCreateWithPriority(&h->stream, cudaStreamNonBlocking, -1));
    C10_CUDA_CHECK(cudaHostAlloc(&h->in, Rows * 3 * sizeof(float), cudaHostAllocMapped));
    C10_CUDA_CHECK(cudaHostAlloc(&h->out, Rows * 7 * sizeof(float), cudaHostAllocMapped));
    C10_CUDA_CHECK(cudaHostAlloc(&h->box, sizeof(Mailbox), cudaHostAllocMapped));
    float *di, *dout;
    Mailbox* mb;
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&di, h->in, 0));
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&dout, h->out, 0));
    C10_CUDA_CHECK(cudaHostGetDevicePointer(&mb, h->box, 0));
    cudaGraph_t captured = nullptr;
    C10_CUDA_CHECK(cudaStreamBeginCapture(h->stream, cudaStreamCaptureModeThreadLocal));
    kernel<<<Rows, block, scratch, h->stream>>>(scene, di, dout, mb);
    auto launch = cudaGetLastError();
    auto end = cudaStreamEndCapture(h->stream, &captured);
    C10_CUDA_CHECK(end);
    auto status = launch == cudaSuccess
        ? cudaGraphInstantiate(&h->graph, captured, nullptr, nullptr, 0) : launch;
    cudaGraphDestroy(captured);
    C10_CUDA_CHECK(status);
    return h;
}
#endif
} // namespace

TORCH_LIBRARY(psdf_witness_2d, m) {
    m.def("evaluate(Tensor A, Tensor B, Tensor mask, Tensor poses, Tensor V, Tensor N, Tensor lengths, Tensor poly_min, Tensor poly_max) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(psdf_witness_2d, CUDA, m) {
    m.impl("evaluate", &evaluate);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#if defined(__linux__)
    py::class_<Engine>(m, "_Engine")
        .def("start", &Engine::start)
        .def("finish", &Engine::finish)
        .def_readonly("pending", &Engine::pending);
    m.def("create_mpc", &create_mpc);
#endif
}
