// Specialized from Box3D distance.c and convex_manifold.c at 3362633.
// Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
// Proxy A is the eight ordered box points, proxy B one point. Keep Box3D's
// simplex region order and independently rounded witness blends.
export const boxSphereGjk = /* wgsl */ `
struct BoxSimplex {
    ids: array<u32,4>, w: array<vec3f,4>, weights: vec4f, count: u32,
}
struct BoxWitness { a: vec3f, b: vec3f, distance: f32, cache: vec2f }
fn boxPoint(half: vec3f, i: u32) -> vec3f {
    let signs = array<vec3f,8>(vec3f(1,1,1),vec3f(-1,1,1),vec3f(-1,-1,1),vec3f(1,-1,1),
        vec3f(1,1,-1),vec3f(-1,1,-1),vec3f(-1,-1,-1),vec3f(1,-1,-1));
    return half*signs[i];
}
fn gjkDot(a: vec3f, b: vec3f, z: u32) -> f32 {
    let p = fence(a*b,z);
    return fence(vec3f(p.x+p.y,0,0),z).x+p.z;
}
fn gjkCross(a: vec3f,b: vec3f,z: u32) -> vec3f {
    return fence(a.yzx*b.zxy,z)-fence(a.zxy*b.yzx,z);
}
fn gjkEdge(a: vec3f,b: vec3f,z: u32) -> vec3f {
    let ab=b-a;
    return vec3f(gjkDot(b,ab,z),-gjkDot(a,ab,z),gjkDot(ab,ab,z));
}
fn gjkTri(a: vec3f,b: vec3f,c: vec3f,z: u32) -> vec4f {
    let n=gjkCross(b-a,c-a,z);
    return vec4f(gjkDot(gjkCross(b,c,z),n,z),gjkDot(gjkCross(c,a,z),n,z),gjkDot(gjkCross(a,b,z),n,z),gjkDot(n,n,z));
}
fn gjkTriple(a: vec3f,b: vec3f,c: vec3f,z: u32) -> f32 { return gjkDot(a,gjkCross(b,c,z),z); }
fn gjkMetric(s: BoxSimplex,z: u32) -> f32 {
    let a=s.w[0]; let b=s.w[1]; let c=s.w[2]; let d=s.w[3];
    if s.count==2u { return sqrt(gjkDot(a-b,a-b,z)); }
    if s.count==3u { let n=gjkCross(b-a,c-a,z); return sqrt(gjkDot(n,n,z))/2.0; }
    if s.count==4u { return gjkTriple(b-a,c-a,d-a,z)/6.0; }
    return 0.0;
}
fn gjkReduce(s: ptr<function,BoxSimplex>, indices: vec3u, w: vec4f, n: u32) {
    let prior=*s; (*s).count=n; (*s).weights=w;
    for(var i=0u;i<n;i++) { (*s).ids[i]=prior.ids[indices[i]]; (*s).w[i]=prior.w[indices[i]]; }
}
fn gjkReduceEdge(s: ptr<function,BoxSimplex>, ids: vec2u, e: vec3f) -> bool {
    if e.z<=0.0 { return false; }
    gjkReduce(s,vec3u(ids,0),vec4f(e.xy/e.z,0,0),2u);
    return true;
}
fn gjkSolve(s: ptr<function,BoxSimplex>, z: u32) -> bool {
    let a=(*s).w[0]; let b=(*s).w[1]; let c=(*s).w[2]; let d=(*s).w[3];
    if (*s).count==1u { (*s).weights=vec4f(1,0,0,0); return true; }
    let ab=gjkEdge(a,b,z);
    if (*s).count==2u {
        if ab.y<=0.0 { gjkReduce(s,vec3u(0),vec4f(1,0,0,0),1u); return true; }
        if ab.x<=0.0 { gjkReduce(s,vec3u(1,0,0),vec4f(1,0,0,0),1u); return true; }
        if ab.z<=0.0 { return false; }
        (*s).weights=vec4f((1.0/ab.z)*ab.xy,0,0); return true;
    }
    let bc=gjkEdge(b,c,z);
    if (*s).count==3u {
        let ca=gjkEdge(c,a,z);
        if ab.y<=0.0 && ca.x<=0.0 { gjkReduce(s,vec3u(0),vec4f(1,0,0,0),1u); return true; }
        if bc.y<=0.0 && ab.x<=0.0 { gjkReduce(s,vec3u(1,0,0),vec4f(1,0,0,0),1u); return true; }
        if ca.y<=0.0 && bc.x<=0.0 { gjkReduce(s,vec3u(2,0,0),vec4f(1,0,0,0),1u); return true; }
        let abc=gjkTri(a,b,c,z);
        if abc.z<=0.0 && all(ab.xy>vec2f(0)) { return gjkReduceEdge(s,vec2u(0,1),ab); }
        if abc.x<=0.0 && all(bc.xy>vec2f(0)) { return gjkReduceEdge(s,vec2u(1,2),bc); }
        if abc.y<=0.0 && all(ca.xy>vec2f(0)) { return gjkReduceEdge(s,vec2u(2,0),ca); }
        if abc.w<=0.0 { return false; }
        (*s).weights=vec4f(abc.xyz/abc.w,0); return true;
    }
    let ac=gjkEdge(a,c,z); let ad=gjkEdge(a,d,z); let cd=gjkEdge(c,d,z); let db=gjkEdge(d,b,z);
    if ab.y<=0.0 && ac.y<=0.0 && ad.y<=0.0 { gjkReduce(s,vec3u(0),vec4f(1,0,0,0),1u); return true; }
    if ab.x<=0.0 && db.x<=0.0 && bc.y<=0.0 { gjkReduce(s,vec3u(1,0,0),vec4f(1,0,0,0),1u); return true; }
    if ac.x<=0.0 && bc.x<=0.0 && cd.y<=0.0 { gjkReduce(s,vec3u(2,0,0),vec4f(1,0,0,0),1u); return true; }
    if ad.x<=0.0 && cd.x<=0.0 && db.y<=0.0 { gjkReduce(s,vec3u(3,0,0),vec4f(1,0,0,0),1u); return true; }
    let acb=gjkTri(a,c,b,z); let abd=gjkTri(a,b,d,z); let adc=gjkTri(a,d,c,z); let bcd=gjkTri(b,c,d,z);
    if abd.z<=0.0 && acb.y<=0.0 && all(ab.xy>vec2f(0)) { return gjkReduceEdge(s,vec2u(0,1),ab); }
    if acb.z<=0.0 && adc.y<=0.0 && all(ac.xy>vec2f(0)) { return gjkReduceEdge(s,vec2u(0,2),ac); }
    if adc.z<=0.0 && abd.y<=0.0 && all(ad.xy>vec2f(0)) { return gjkReduceEdge(s,vec2u(0,3),ad); }
    if acb.x<=0.0 && bcd.z<=0.0 && all(bc.xy>vec2f(0)) { return gjkReduceEdge(s,vec2u(1,2),bc); }
    if adc.x<=0.0 && bcd.x<=0.0 && all(cd.xy>vec2f(0)) { return gjkReduceEdge(s,vec2u(2,3),cd); }
    if abd.x<=0.0 && bcd.y<=0.0 && all(db.xy>vec2f(0)) { return gjkReduceEdge(s,vec2u(3,1),db); }
    let volume=gjkTriple(b-a,c-a,d-a,z); let sign=select(1.0,-1.0,volume<0.0);
    let abcd=sign*vec4f(gjkTriple(b,c,d,z),gjkTriple(a,d,c,z),gjkTriple(a,b,d,z),gjkTriple(a,c,b,z));
    let faces=array<vec4f,4>(acb,abd,adc,bcd);
    let ids=array<vec3u,4>(vec3u(0,2,1),vec3u(0,1,3),vec3u(0,3,2),vec3u(1,2,3));
    for(var i=0u;i<4u;i++) {
        let f=faces[i];
        if abcd[3u-i]<0.0 && all(f.xyz>vec3f(0)) {
            if f.w<=0.0 { return false; }
            gjkReduce(s,ids[i],vec4f(f.xyz/f.w,0),3u); return true;
        }
    }
    if abs(volume)<=0.0 { return false; }
    (*s).weights=abcd/abs(volume); return true;
}
fn gjkBlend(s: BoxSimplex, v: array<vec3f,4>, z: u32) -> vec3f {
    if s.count==1u { return v[0]; }
    let ab=fence(v[0]*s.weights.x,z)+fence(v[1]*s.weights.y,z);
    if s.count==2u { return ab; }
    if s.count==3u { return fence(ab,z)+fence(v[2]*s.weights.z,z); }
    return fence(ab,z)+fence(fence(v[2]*s.weights.z,z)+fence(v[3]*s.weights.w,z),z);
}
fn boxPointDistance(half: vec3f,c: vec3f,cache: vec2f,z: u32) -> BoxWitness {
    var s: BoxSimplex;
    let packed=u32(cache.x); s.count=packed&7u;
    for(var i=0u;i<s.count;i++) {
        s.ids[i]=(packed>>(3u+3u*i))&7u; s.w[i]=c-boxPoint(half,s.ids[i]);
    }
    let metric=gjkMetric(s,z);
    if metric<1.1920929e-7 || metric<0.5*cache.y || 2.0*cache.y<metric { s.count=0u; }
    if s.count==0u { s.count=1u; s.ids[0]=0u; s.w[0]=c-boxPoint(half,0u); }
    var backup=s; var previous=3.4028234e38; var overlap=false;
    for(var it=0u;it<32u;it++) {
        if !gjkSolve(&s,z) { s=backup; break; }
        if s.count==4u { overlap=true; break; }
        let closest=gjkBlend(s,s.w,z); let dist=gjkDot(closest,closest,z);
        if dist>=previous { s=backup; break; }
        previous=dist;
        var dir=-s.w[0];
        if s.count==2u { let ab=s.w[1]-s.w[0]; dir=gjkCross(gjkCross(ab,-s.w[0],z),ab,z); }
        if s.count==3u {
            let n=gjkCross(s.w[1]-s.w[0],s.w[2]-s.w[0],z);
            dir=select(-n,n,gjkDot(n,s.w[0],z)<0.0);
        }
        if gjkDot(dir,dir,z)<1.17549435e-35 { overlap=true; break; }
        let origin=boxPoint(half,0u);
        var id=0u; var best=0.0;
        for(var j=1u;j<8u;j++) {
            let value=gjkDot(-dir,boxPoint(half,j)-origin,z);
            if value>best { best=value; id=j; }
        }
        backup=s; var duplicate=false;
        for(var j=0u;j<s.count;j++) { duplicate=duplicate || s.ids[j]==id; }
        if duplicate { break; }
        s.ids[s.count]=id; s.w[s.count]=c-boxPoint(half,id); s.count++;
    }
    var wa: array<vec3f,4>; var wb: array<vec3f,4>; var next=s.count;
    for(var i=0u;i<s.count;i++) {
        wa[i]=boxPoint(half,s.ids[i]); wb[i]=c; next|=s.ids[i]<<(3u+3u*i);
    }
    let a=gjkBlend(s,wa,z); let b=select(gjkBlend(s,wb,z),a,s.count==4u);
    let d=b-a;
    return BoxWitness(a,b,select(sqrt(gjkDot(d,d,z)),0.0,overlap),select(vec2f(f32(next),gjkMetric(s,z)),cache,overlap));
}
`;
