// Derived from Box3D joint.c, revolute_joint.c and solver.c.
// Copyright (c) 2026 Erin Catto. MIT license: ../LICENSE-BOX3D.
#include <cuda_runtime.h>
#include <node_api.h>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using V = float3;
using Q = float4;
__device__ V v(float x, float y, float z) { return {x,y,z}; }
__device__ V xyz(Q a) { return {a.x,a.y,a.z}; }
__device__ Q pack(V a, float w = 0) { return {a.x,a.y,a.z,w}; }
__device__ V operator+(V a,V b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
__device__ V operator-(V a,V b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
__device__ V operator*(float s,V a) { return {s*a.x,s*a.y,s*a.z}; }
__device__ float dot(V a,V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
__device__ V cross(V a,V b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
__device__ Q conjugate(Q a) { return {-a.x,-a.y,-a.z,a.w}; }
__device__ Q quat(Q a,Q b) {
    return pack(a.w*xyz(b)+b.w*xyz(a)+cross(xyz(a),xyz(b)),a.w*b.w-dot(xyz(a),xyz(b)));
}
__device__ V rotate(Q q,V a) { return a+2.0f*cross(xyz(q),cross(xyz(q),a)+q.w*a); }
struct Matrix { V x,y,z; };
__device__ V mul(Matrix a,V b) { return b.x*a.x+b.y*a.y+b.z*a.z; }
__device__ Matrix mul(Matrix a, Matrix b) { return {mul(a,b.x),mul(a,b.y),mul(a,b.z)}; }
__device__ Matrix transpose(Matrix m) {
    return {{m.x.x,m.y.x,m.z.x},{m.x.y,m.y.y,m.z.y},{m.x.z,m.y.z,m.z.z}};
}
__device__ Matrix operator-(Matrix a,Matrix b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
__device__ Matrix operator+(Matrix a,Matrix b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
__device__ Matrix operator*(float s,Matrix a) { return {s*a.x,s*a.y,s*a.z}; }
__device__ Matrix inverse(Matrix a) {
    const V x=cross(a.y,a.z), y=cross(a.z,a.x), z=cross(a.x,a.y);
    const float d=dot(a.x,x);
    return d==0 ? Matrix{} : (1.0f/d)*transpose({x,y,z});
}
__device__ Matrix skew(V a) { return {{0,a.z,-a.y},{-a.z,0,a.x},{a.y,-a.x,0}}; }
struct Body {
    Q p,q,v,w,dp,dq,mass,ix,iy,iz,localX,localY,localZ,center,torque,origin,reserved;
};
struct Joint {
    uint4 ids;
    Q anchorA,anchorB,localQA,localQB,qa,qb,ra,rb,dc,linear,angular,axisX,axisY,
      options,limits,spring,motor,bounds,axisZ,swingAxis,twistAxis,goal;
};
static_assert(sizeof(Body)==68*sizeof(float));
static_assert(sizeof(Joint)==92*sizeof(float));
constexpr float h=1.0f/240.0f;
__device__ Matrix inertia(const Body& b) { return {xyz(b.ix),xyz(b.iy),xyz(b.iz)}; }
__device__ V unit(V a) {
    float m=sqrtf(dot(a,a));
    return m>0 ? v(a.x/m,a.y/m,a.z/m) : V{};
}
__device__ float reciprocal(float x) { return x>0 ? 1.0f/x : 0; }
struct Drive {
    Q frameA, frameB;
    Q limits; // midpoint, lower, upper, force cap
    float kp;
};
__device__ float clamp(float x,float lo,float hi) { return fminf(fmaxf(x,lo),hi); }
__global__ void applyTargets(Body* bodies,const Joint* joints,const Drive* drive,
                             const float* targets,unsigned worlds,unsigned nb,unsigned nj) {
    auto world=blockIdx.x*blockDim.x+threadIdx.x;
    if(world>=worlds) return;
    for(unsigned i=1;i<nb;++i) bodies[world*nb+i].torque={};
    for(unsigned i=0;i<nj;++i) {
        const auto k=world*nj+i;
        const auto ids=joints[k].ids;
        auto& a=bodies[ids.x]; auto& b=bodies[ids.y];
        const auto d=drive[i];
        const Q qa=quat(a.q,d.frameA), qb=quat(b.q,d.frameB);
        const Q rel=quat(conjugate(qa),qb);
        const float angle=2.0f*atan2f(rel.w>=0 ? rel.z : -rel.z,fabsf(rel.w))+d.limits.x;
        const float goal=clamp(targets[k],d.limits.y,d.limits.z);
        const V torque=clamp(d.kp*(goal-angle),-d.limits.w,d.limits.w)*rotate(qa,{0,0,1});
        a.torque=pack(xyz(a.torque)-torque);
        b.torque=pack(xyz(b.torque)+torque);
    }
}
__global__ void prepareBodies(Body* bodies, unsigned count) {
    auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    auto& b=bodies[i];
    Matrix r={rotate(b.q,{1,0,0}),rotate(b.q,{0,1,0}),rotate(b.q,{0,0,1})};
    Matrix local={xyz(b.localX),xyz(b.localY),xyz(b.localZ)};
    auto m=mul(mul(r,local),transpose(r));
    b.ix=pack(m.x); b.iy=pack(m.y); b.iz=pack(m.z);
    b.dp={}; b.dq={0,0,0,1};
}
__global__ void prepareJoints(const Body* bodies,Joint* joints,unsigned count) {
    auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    auto& j=joints[i];
    const auto& a=bodies[j.ids.x]; const auto& b=bodies[j.ids.y];
    j.qa=quat(a.q,j.localQA); j.qb=quat(b.q,j.localQB);
    j.ra=pack(rotate(a.q,xyz(j.anchorA)-xyz(a.center)));
    j.rb=pack(rotate(b.q,xyz(j.anchorB)-xyz(b.center)));
    j.dc=pack(xyz(b.p)-xyz(a.p));
    Q rel=quat(conjugate(j.qa),j.qb);
    const V x={1,0,0}, y={0,1,0}, z={0,0,1};
    j.axisX=pack(0.5f*rotate(j.qa,rel.w*x+cross(xyz(rel),x)));
    j.axisY=pack(0.5f*rotate(j.qa,rel.w*y+cross(xyz(rel),y)));
    Matrix sum={xyz(a.ix)+xyz(b.ix),xyz(a.iy)+xyz(b.iy),xyz(a.iz)+xyz(b.iz)};
    V az=rotate(j.qa,z), bz=rotate(j.qb,z);
    V swing=unit(cross(az,bz));
    V jac=az+sqrtf((rel.x*rel.x+rel.y*rel.y)/(rel.z*rel.z+rel.w*rel.w))*cross(swing,az);
    j.axisZ=pack(az,reciprocal(dot(az,mul(sum,az))));
    j.swingAxis=pack(swing,reciprocal(dot(swing,mul(sum,swing))));
    j.twistAxis=pack(jac,reciprocal(dot(jac,mul(sum,jac))));
}
__global__ void velocities(Body* bodies,unsigned count,V gravity) {
    auto i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count) return;
    auto& b=bodies[i];
    if(b.mass.x==0) return;
    b.v=pack(xyz(b.v)+h*gravity,b.v.w);
    b.w=pack(xyz(b.w)+h*mul(inertia(b),xyz(b.torque)),b.w.w);
    const Q q=quat(b.dq,b.q);
    const Matrix il=inverse({xyz(b.localX),xyz(b.localY),xyz(b.localZ)});
    const float mean=(il.x.x+il.y.y+il.z.z)/3.0f;
    const V d={il.x.x-mean,il.y.y-mean,il.z.z-mean};
    const float deviation=dot(d,d)+2.0f*(il.y.x*il.y.x+il.z.x*il.z.x+il.z.y*il.z.y);
    if(2.0f*deviation<=3.0f*0.2f*0.2f*mean*mean) return;
    const V omega=rotate(conjugate(q),xyz(b.w)), iw=mul(il,omega);
    const V residual=h*cross(omega,iw);
    const Matrix jacobian=il+h*(mul(skew(omega),il)-skew(iw));
    b.w=pack(rotate(q,omega-mul(inverse(jacobian),residual)));
}
void check(cudaError_t error) {
    if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void check(napi_status status) {
    if(status!=napi_ok) throw std::runtime_error("Invalid CUDA step addon argument");
}
struct Buffer {
    void* data=nullptr;
    size_t bytes=0;
    ~Buffer() { if(data) cudaFree(data); }
    void allocate(size_t size) { bytes=size; if(bytes) check(cudaMalloc(&data,bytes)); }
    template<class T> T* as() const { return static_cast<T*>(data); }
};
struct Step {
    Buffer rows[4], backup[4], drives, targets;
    unsigned worlds, nb, nj;
    V gravity;
};
struct View { void* data; size_t bytes; };
View view(napi_env env,napi_value value,napi_typedarray_type expected) {
    View result; napi_typedarray_type type;
    check(napi_get_typedarray_info(env,value,&type,&result.bytes,&result.data,nullptr,nullptr));
    if(type!=expected) throw std::runtime_error("Unexpected CUDA row type");
    result.bytes*=4;
    return result;
}
void upload(Buffer& buffer,View host) {
    buffer.allocate(host.bytes);
    if(host.bytes) check(cudaMemcpy(buffer.data,host.data,host.bytes,cudaMemcpyHostToDevice));
}
unsigned integer(napi_env env,napi_value arg) {
    unsigned result;
    check(napi_get_value_uint32(env,arg,&result));
    return result;
}
void apply(Step& s) {
    applyTargets<<<(s.worlds+63)/64,64>>>(s.rows[0].as<Body>(),s.rows[1].as<Joint>(),
        s.drives.as<Drive>(),s.targets.as<float>(),s.worlds,s.nb,s.nj);
    check(cudaGetLastError());
}
void advance(Step& s) {
    apply(s);
    const unsigned nb=s.worlds*s.nb, nj=s.worlds*s.nj;
    prepareBodies<<<(nb+63)/64,64>>>(s.rows[0].as<Body>(),nb);
    check(cudaGetLastError());
    prepareJoints<<<(nj+63)/64,64>>>(s.rows[0].as<Body>(),s.rows[1].as<Joint>(),nj);
    check(cudaGetLastError());
    velocities<<<(nb+63)/64,64>>>(s.rows[0].as<Body>(),nb,s.gravity);
    check(cudaGetLastError());
}
template<napi_value (*Fn)(napi_env,napi_callback_info)>
napi_value guarded(napi_env env,napi_callback_info info) {
    try { return Fn(env,info); }
    catch(const std::exception& error) { napi_throw_error(env,nullptr,error.what()); return nullptr; }
}
napi_value create(napi_env env,napi_callback_info info) {
    size_t argc=9; napi_value args[9];
    check(napi_get_cb_info(env,info,&argc,args,nullptr,nullptr));
    if(argc!=9) throw std::runtime_error("Expected worlds, body count, joint count, gravity, rows and drive");
    auto s=std::make_unique<Step>();
    s->worlds=integer(env,args[0]); s->nb=integer(env,args[1]); s->nj=integer(env,args[2]);
    const auto gravity=view(env,args[3],napi_float32_array);
    if(!s->worlds || !s->nb || !s->nj || gravity.bytes!=12) throw std::runtime_error("Invalid scene dimensions");
    const auto g=static_cast<const float*>(gravity.data);
    s->gravity={g[0],g[1],g[2]};
    for(unsigned i=0;i<4;++i) {
        const auto host=view(env,args[4+i],napi_uint32_array);
        if((i==0 && host.bytes!=sizeof(Body)*s->worlds*s->nb) ||
           (i==1 && host.bytes!=sizeof(Joint)*s->worlds*s->nj)) throw std::runtime_error("Invalid row size");
        upload(s->rows[i],host);
        s->backup[i].allocate(host.bytes);
    }
    const auto drive=view(env,args[8],napi_float32_array);
    if(drive.bytes!=13*4*s->nj) throw std::runtime_error("Invalid drive size");
    // Drive has float4 alignment; transfer packed TS rows through aligned host rows.
    auto padded=std::make_unique<Drive[]>(s->nj);
    auto d=static_cast<const float*>(drive.data);
    for(unsigned j=0;j<s->nj;++j,d+=13) padded[j]={{d[0],d[1],d[2],d[3]},
        {d[4],d[5],d[6],d[7]},{d[8],d[9],d[10],d[11]},d[12]};
    upload(s->drives,{padded.get(),sizeof(Drive)*s->nj});
    s->targets.allocate(sizeof(float)*s->worlds*s->nj);
    napi_value handle;
    check(napi_create_external(env,s.get(),[](napi_env,void* ptr,void*) { delete static_cast<Step*>(ptr); },nullptr,&handle));
    s.release();
    return handle;
}
napi_value command(napi_env env,napi_callback_info info) {
    size_t argc=4; napi_value args[4];
    check(napi_get_cb_info(env,info,&argc,args,nullptr,nullptr));
    if(argc<2) throw std::runtime_error("Expected CUDA handle and operation");
    void* ptr;
    check(napi_get_value_external(env,args[0],&ptr));
    auto& s=*static_cast<Step*>(ptr);
    switch(integer(env,args[1])) {
    case 0: {
        if(argc!=3) throw std::runtime_error("Expected targets");
        auto src=view(env,args[2],napi_float32_array);
        if(src.bytes!=s.targets.bytes) throw std::runtime_error("Invalid target size");
        check(cudaMemcpy(s.targets.data,src.data,src.bytes,cudaMemcpyHostToDevice));
        break;
    }
    case 1: apply(s); break;
    case 2: advance(s); break;
    case 3: case 4: {
        const bool capture=integer(env,args[1])==3;
        for(unsigned i=0;i<4;++i) if(s.rows[i].bytes) check(cudaMemcpy(
            capture ? s.backup[i].data : s.rows[i].data,
            capture ? s.rows[i].data : s.backup[i].data,s.rows[i].bytes,cudaMemcpyDeviceToDevice));
        break;
    }
    case 5: {
        if(argc!=4) throw std::runtime_error("Expected row index and destination");
        unsigned i=integer(env,args[2]);
        auto host=view(env,args[3],napi_uint32_array);
        if(i>=4 || host.bytes>s.rows[i].bytes) throw std::runtime_error("Invalid readback size");
        if(host.bytes) check(cudaMemcpy(host.data,s.rows[i].data,host.bytes,cudaMemcpyDeviceToHost));
        break;
    }
    case 6: check(cudaDeviceSynchronize()); break;
    default: throw std::runtime_error("Unknown CUDA operation");
    }
    napi_value result;
    check(napi_get_undefined(env,&result));
    return result;
}
} // namespace

NAPI_MODULE_INIT() {
    napi_property_descriptor methods[] = {
        {"create",nullptr,guarded<create>,nullptr,nullptr,nullptr,napi_default,nullptr},
        {"command",nullptr,guarded<command>,nullptr,nullptr,nullptr,napi_default,nullptr},
    };
    napi_define_properties(env,exports,2,methods);
    return exports;
}
