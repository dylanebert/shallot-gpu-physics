// Derived from Box3D manifold.c, distance.c and contact_solver.c and Shallot
// contact_wide.rs. Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
import { boxSphereGjk } from "./box-sphere";

export const CONTACT_FLOATS = 84;
export const SHAPE_FLOATS = 12;
export const SHAPE_KIND = { capsule: 0, sphere: 1, box: 2 } as const;
export const contacts = (cachedBoxSphere = false) => /* wgsl */ `
struct Point {
    ra: vec4f, rb: vec4f,
    impulse: vec4f, // normal, total normal, incoming speed, lever arm
    stored: vec4f, // persisted normal impulse, feature id
}
struct Shape {
    info: vec4u, // body, kind (0 capsule, 1 sphere, 2 box), unused, zero (fence's word)
    a: vec4f, // capsule center 1 or sphere center, radius
    b: vec4f, // capsule center 2, sphere center or box half extents
}
struct Contact {
    ids: vec4u, // endpoints, color, point count
    shapes: vec4u, // scene shape indices
    material: vec4f, // friction, rolling resistance, restitution, box-sphere simplex count/indices
    normal: vec4f, // normal xyz, box-sphere simplex metric
    t1: vec4f, t2: vec4f,
    ca: vec4f, cb: vec4f, tm: vec4f,
    friction: vec4f, // tangent impulse xy, twist mass, twist impulse
    rolling: vec4f,
    storedF: vec4f, storedR: vec4f,
    points: array<Point,2>,
}
@group(0) @binding(2) var<storage,read_write> contacts: array<Contact>;
@group(0) @binding(4) var<storage,read> shapes: array<Shape>;
struct Clip { vertices: array<vec4f,2>, count: u32 }
fn clipSegment(segment: Clip, normal: vec3f, offset: f32) -> Clip {
    var result: Clip;
    if segment.count<2u { return result; }
    let p=segment.vertices[0]; let q=segment.vertices[1];
    let d1=dot(normal,p.xyz)-offset; let d2=dot(normal,q.xyz)-offset;
    if d1<=0.0 { result.vertices[result.count]=p; result.count++; }
    if d2<=0.0 { result.vertices[result.count]=q; result.count++; }
    if d1*d2<0.0 {
        let t=d1/(d1-d2); let feature=select(q.w,p.w,d1>0.0);
        result.vertices[result.count]=vec4f((1.0-t)*p.xyz+t*q.xyz,feature); result.count++;
    }
    return result;
}
// WGSL lets an implementation reassociate: the A10G's driver computed (anchor + originA) - originB,
// losing an ulp of a coordinate meters from the world origin, where Box3D takes the origins' exact
// difference first. Or-ing in a word the compiler cannot see, always zero, keeps a value whole.
fn fence(v: vec3f, zero: u32) -> vec3f { return bitcast<vec3f>(bitcast<vec3u>(v)|vec3u(zero)); }
// Box3D's math_functions.h in its operation order, where manifold inputs are ill-conditioned.
fn dot3(a: vec3f, b: vec3f) -> f32 { return a.x*b.x+a.y*b.y+a.z*b.z; }
fn cross3(a: vec3f, b: vec3f) -> vec3f { return vec3f(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x); }
fn rotateVector(q: vec4f, v: vec3f) -> vec3f { return v+2.0*cross3(q.xyz,cross3(q.xyz,v)+q.w*v); }
fn invRotateVector(q: vec4f, v: vec3f) -> vec3f { return v+2.0*cross3(q.xyz,cross3(q.xyz,v)-q.w*v); }
fn invMulQuat(a: vec4f, b: vec4f) -> vec4f {
    return vec4f(cross3(b.xyz,a.xyz)+a.w*b.xyz-b.w*a.xyz,a.w*b.w+dot3(a.xyz,b.xyz));
}
fn matrixFromQuat(q: vec4f) -> mat3x3f {
    let xx=q.x*q.x; let yy=q.y*q.y; let zz=q.z*q.z; let xy=q.x*q.y; let xz=q.x*q.z; let xw=q.x*q.w;
    let yz=q.y*q.z; let yw=q.y*q.w; let zw=q.z*q.w;
    return mat3x3f(vec3f(1.0-2.0*(yy+zz),2.0*(xy+zw),2.0*(xz-yw)),vec3f(2.0*(xy-zw),1.0-2.0*(xx+zz),2.0*(yz+xw)),
        vec3f(2.0*(xz+yw),2.0*(yz-xw),1.0-2.0*(xx+yy)));
}
fn mulMV(m: mat3x3f, a: vec3f) -> vec3f {
    return vec3f(m[0].x*a.x+m[1].x*a.y+m[2].x*a.z,m[0].y*a.x+m[1].y*a.y+m[2].y*a.z,m[0].z*a.x+m[1].z*a.y+m[2].z*a.z);
}
// b3GetLengthAndNormalize: the unit vector in xyz, the length in w.
fn lengthAndNormalize(a: vec3f) -> vec4f {
    let lengthSquared=a.x*a.x+a.y*a.y+a.z*a.z;
    if lengthSquared<=1000.0*1.17549435e-38 { return vec4f(0); }
    let length=sqrt(lengthSquared); let s=1.0/length;
    return vec4f(s*a.x,s*a.y,s*a.z,length);
}
fn pointSegment(a: vec3f,b: vec3f,p: vec3f) -> vec3f {
    let d=b-a; let alpha=dot(d,p-a);
    if alpha<=0.0 { return a; }
    let denominator=dot(d,d); if alpha>denominator { return b; }
    return a+(alpha/denominator)*d;
}
// Box3D b3SegmentDistance: closest points of segments p1-q1 and p2-q2.
fn segmentDistance(p1: vec3f,q1: vec3f,p2: vec3f,q2: vec3f) -> mat2x3f {
    let d1=q1-p1; let d2=q2-p2; let r=p1-p2;
    let a=dot3(d1,d1); let b=dot3(d1,d2); let c=dot3(d1,r); let e=dot3(d2,d2); let f=dot3(d2,r);
    let tiny=100.0*1.1920929e-7;
    if a<tiny && e<tiny { return mat2x3f(p1,p2); }
    if a<tiny { return mat2x3f(p1,p2+clamp(f/e,0.0,1.0)*d2); }
    if e<tiny { return mat2x3f(p1+clamp(-c/a,0.0,1.0)*d1,p2); }
    let denom=a*e-b*b;
    var s1=0.0; if denom>1000.0*1.17549435e-38 { s1=clamp((b*f-c*e)/denom,0.0,1.0); }
    var s2=(b*s1+f)/e;
    if s2<0.0 { s1=clamp(-c/a,0.0,1.0); s2=0.0; }
    else if s2>1.0 { s1=clamp((b-c)/a,0.0,1.0); s2=1.0; }
    return mat2x3f(p1+s1*d1,p2+s2*d2);
}
fn perpendicular(n: vec3f) -> vec3f {
    if abs(n.x)>0.5 { return unit(vec3f(n.y,-n.x,0)); }
    return unit(vec3f(0,n.z,-n.y));
}
fn preparePoint(c: Contact, ra: vec3f, rb: vec3f, separation: f32, feature: f32, a: Body, b: Body) -> Point {
    var p: Point;
    let n=c.normal.xyz;
    let an=cross(ra,n); let bn=cross(rb,n);
    p.ra=vec4f(ra,separation-dot3(rb-ra,n));
    p.rb=vec4f(rb,reciprocal(a.mass.x+b.mass.x+dot(an,inertia(a)*an)+dot(bn,inertia(b)*bn)));
    var old=0.0;
    for(var i=0u;i<c.ids.w;i++) {
        if c.points[i].stored.y==feature { old=c.points[i].stored.x; }
    }
    p.impulse=vec4f(old,0,dot(n,b.v.xyz+cross(b.w.xyz,rb)-a.v.xyz-cross(a.w.xyz,ra)),0);
    p.stored=vec4f(old,feature,separation,0);
    return p;
}
struct Local {
    n: vec3f, count: u32,
    positions: array<vec3f,2>, separations: array<f32,2>, features: array<f32,2>,
}
// Box3D b3CollideHullAndCapsule for a box, as this scene reaches it: the capsule over its top face.
// Inputs and outputs are in the box's frame; the face's side planes clip the capsule segment.
fn boxCapsule(ext: vec3f, p: vec3f, q: vec3f, r: f32) -> Local {
    var m: Local;
    var segment=Clip(array<vec4f,2>(vec4f(p,0),vec4f(q,65537)),2u);
    segment=clipSegment(segment,X,ext.x); segment=clipSegment(segment,-X,ext.x);
    segment=clipSegment(segment,Z,ext.z); segment=clipSegment(segment,-Z,ext.z);
    let cp=segment.vertices[0].xyz; let cq=segment.vertices[1].xyz;
    if segment.count==2u && min(cp.y,cq.y)-ext.y<=r+0.02 {
        m.n=Y; m.count=2u;
        let s1=cp.y-ext.y; let s2=cq.y-ext.y;
        m.positions[0]=cp-0.5*(r+s1)*Y; m.positions[1]=cq-0.5*(r+s2)*Y;
        m.separations[0]=s1-r; m.separations[1]=s2-r;
        m.features[0]=segment.vertices[0].w; m.features[1]=segment.vertices[1].w;
    }
    return m;
}
${
    cachedBoxSphere
        ? boxSphereGjk +
          /* wgsl */ `
// b3CollideHullAndSphere, with the box's ordered point and plane proxies.
fn boxSphere(ext: vec3f, c: vec3f, r: f32, cache: ptr<function,vec2f>, z: u32) -> Local {
    var m: Local;
    let witness=boxPointDistance(ext,c,*cache,z);
    *cache=witness.cache;
    let distance=witness.distance;
    if distance>r+0.02 { *cache=vec2f(0); return m; }
    m.count=1u;
    if distance>100.0*1.1920929e-7 {
        m.n=(1.0/distance)*(witness.b-witness.a); m.separations[0]=distance-r;
    } else {
        var best=-3.4028234e38; var normal=-X;
        let faces=array<vec3f,6>(-X,X,-Y,Y,-Z,Z);
        for (var k=0u; k<6u; k++) {
            let face=faces[k]; let s=dot(face,c)-dot(abs(face),ext);
            if s>best { best=s; normal=face; }
        }
        m.n=normal; m.separations[0]=best-r;
    }
    let ca=c-fence(gjkDot(c-witness.a,m.n,z)*m.n,z);
    let cb=c-fence(r*m.n,z);
    m.positions[0]=0.5*ca+0.5*cb;
    return m;
}`
        : /* wgsl */ `
// Legacy scenes retain their qualified analytic path. Go1's large ground
// requires the upstream witness arithmetic, not the exact closest box point.
fn boxSphereAnalytic(ext: vec3f, c: vec3f, r: f32) -> Local {
    var m: Local;
    let closest=clamp(c,-ext,ext); let distance=length(c-closest);
    if distance>r+0.02 { return m; }
    m.count=1u;
    if distance>100.0*1.1920929e-7 {
        m.n=(c-closest)/distance; m.separations[0]=distance-r;
        m.positions[0]=0.5*(closest+c-r*m.n);
    } else {
        var best=-3.4028234e38; var normal=X;
        let faces=array<vec3f,6>(X,-X,Y,-Y,Z,-Z);
        for (var k=0u; k<6u; k++) {
            let face=faces[k]; let s=dot(face,c)-dot(abs(face),ext);
            if s>best { best=s; normal=face; }
        }
        m.n=normal; m.separations[0]=best-r; m.positions[0]=0.5*(c+c-r*normal);
    }
    return m;
}`
}
// Box3D b3CollideSpheres and b3CollideCapsuleAndSphere: center b against segment a1-a2.
fn segmentSphere(a1: vec3f, a2: vec3f, ra: f32, b: vec3f, rb: f32) -> Local {
    var m: Local;
    let closest=pointSegment(a1,a2,b); let offset=b-closest;
    let distanceSq=dot(offset,offset); let radius=ra+rb;
    if distanceSq>(radius+0.02)*(radius+0.02) { return m; }
    let distance=sqrt(distanceSq); var n=Y;
    if distance*distance>1000.0*1.17549435e-38 { n=offset/distance; }
    m.n=n; m.count=1u; m.separations[0]=distance-radius;
    m.positions[0]=0.5*(b-rb*n+closest+ra*n);
    return m;
}
// Box3D b3CollideCapsules, in segment A's body frame.
fn capsules(a1: vec3f, a2: vec3f, ra: f32, b1: vec3f, b2: vec3f, rb: f32) -> Local {
    var m: Local;
    let radius=ra+rb; let maxDistance=radius+0.02; let minDistance=0.01*0.005;
    let result=segmentDistance(a1,a2,b1,b2);
    let offset=result[1]-result[0];
    let distanceSquared=dot3(offset,offset);
    if distanceSquared>maxDistance*maxDistance || distanceSquared<minDistance*minDistance { return m; }
    let edgeA=lengthAndNormalize(a2-a1); let edgeB=lengthAndNormalize(b2-b1);
    if edgeA.w<0.005 || edgeB.w<0.005 { return m; }
    let axis=cross3(edgeA.xyz,edgeB.xyz);
    if dot3(axis,axis)<0.05*0.05 {
        // B clipped to A's side planes; SINGLE and B's first vertex both pack to feature id zero.
        var segment=Clip(array<vec4f,2>(vec4f(b1,0),vec4f(b2,65537)),2u);
        segment=clipSegment(segment,-edgeA.xyz,-dot3(edgeA.xyz,a1));
        if segment.count==2u { segment=clipSegment(segment,edgeA.xyz,dot3(edgeA.xyz,a2)); }
        if segment.count==2u {
            let p=segment.vertices[0].xyz; let q=segment.vertices[1].xyz;
            let cp=pointSegment(a1,a2,p); let cq=pointSegment(a1,a2,q);
            let d1=sqrt(dot3(p-cp,p-cp)); let d2=sqrt(dot3(q-cq,q-cq));
            if d1<=radius && d2<=radius {
                if d1<minDistance || d2<minDistance { return m; }
                let n1=(1.0/d1)*(p-cp); let n2=(1.0/d2)*(q-cq);
                let sum=n1+n2; let lengthSquared=dot3(sum,sum);
                var n=vec3f(0); if lengthSquared>1000.0*1.17549435e-38 { n=(1.0/sqrt(lengthSquared))*sum; }
                m.n=n; m.count=2u;
                m.positions[0]=0.5*((p+ra*n1)+cp-rb*n);
                m.positions[1]=0.5*((q+ra*n2)+cq-rb*n);
                m.separations[0]=d1-radius; m.separations[1]=d2-radius;
                m.features[0]=segment.vertices[0].w; m.features[1]=segment.vertices[1].w;
                return m;
            }
        }
    }
    let normal=lengthAndNormalize(offset);
    m.n=normal.xyz; m.count=1u;
    m.positions[0]=0.5*((result[0]+ra*m.n)+result[1]-rb*m.n);
    m.separations[0]=normal.w-radius;
    return m;
}
@compute @workgroup_size(64) fn prepareContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i>=arrayLength(&contacts) { return; }
    var c=contacts[i]; let old=c;
    if dynamicContacts {
        // Box3D destroys a contact whose fat AABBs separate; it computes no manifold.
        if (c.shapes.z&1u)==0u { return; }
        if !fatOverlap(broadBase(i/contactsPerWorld),c.shapes.x,c.shapes.y) {
            c.shapes.z|=4u; c.ids.w=0u; contacts[i]=c; return;
        }
    }
    let a=bodies[c.ids.x]; let b=bodies[c.ids.y];
    let sa=shapes[c.shapes.x]; let sb=shapes[c.shapes.y];
    // Shape B in body A's origin frame, as b3InvMulWorldTransforms from the stored origins.
    let originA=a.origin.xyz; let originB=b.origin.xyz;
    let originAB=fence(originA-originB,sa.info.w);
    let relativeQ=invMulQuat(a.q,b.q); let relativeP=invRotateVector(a.q,-originAB);
    let b1=rotateVector(relativeQ,sb.a.xyz)+relativeP;
    let b2=rotateVector(relativeQ,sb.b.xyz)+relativeP;
    var m: Local;
    ${cachedBoxSphere ? "var cache=vec2f(c.material.w,c.normal.w);" : ""}
    if sa.info.y==2u {
        if sb.info.y==0u { m=boxCapsule(sa.b.xyz,b1,b2,sb.a.w); } else {
            m=${cachedBoxSphere ? "boxSphere(sa.b.xyz,b1,sb.a.w,&cache,sa.info.w)" : "boxSphereAnalytic(sa.b.xyz,b1,sb.a.w)"};
        }
    } else if sb.info.y==1u {
        m=segmentSphere(sa.a.xyz,sa.b.xyz,sa.a.w,b1,sb.a.w);
    } else {
        m=capsules(sa.a.xyz,sa.b.xyz,sa.a.w,b1,b2,sb.a.w);
    }
    // b3ComputeConvexManifold and b3UpdateContact: anchors from frame A, then from each center of mass.
    let count=m.count; let matrixA=matrixFromQuat(a.q); let n=mulMV(matrixA,m.n);
    let centerA=rotateVector(a.q,a.center.xyz); let centerB=rotateVector(b.q,b.center.xyz);
    var anchorsA: array<vec3f,2>; var anchorsB: array<vec3f,2>; let separations=m.separations; let features=m.features;
    for(var k=0u;k<count;k++) {
        let anchor=mulMV(matrixA,m.positions[k]);
        anchorsA[k]=anchor-centerA; anchorsB[k]=(anchor+originAB)-centerB;
    }
    ${cachedBoxSphere ? "c.material.w=cache.x; c.normal=vec4f(n,cache.y);" : "c.normal=vec4f(n,0);"} c.t1=vec4f(perpendicular(n),0); c.t2=vec4f(cross(c.t1.xyz,n),0);
    c.ca=vec4f(0); c.cb=vec4f(0); var weight=0.0;
    for(var k=0u;k<count;k++) {
        // Use prior manifold's feature ids to recover normal impulses.
        var source=old; source.normal=c.normal;
        let p=preparePoint(source,anchorsA[k],anchorsB[k],separations[k],features[k],a,b);
        c.points[k]=p;
        let w=min(max(2.0-separations[k]*(1.0/0.02),1e-10),1.0);
        c.ca+=vec4f(w*p.ra.xyz,0); c.cb+=vec4f(w*p.rb.xyz,0); weight+=w;
    }
    c.ids.w=count;
    if dynamicContacts {
        let touching=(c.shapes.z&2u)!=0u;
        if count>0u && !touching { c.shapes.z|=8u; } else if count==0u && touching { c.shapes.z|=16u; }
    }
    if count==0u { c.storedF=vec4f(0); c.storedR=vec4f(0); contacts[i]=c; return; }
    let invWeight=1.0/weight; c.ca*=invWeight; c.cb*=invWeight;
    for(var k=0u;k<count;k++) { c.points[k].impulse.w=length(c.points[k].ra.xyz-c.ca.xyz); }
    let ia=inertia(a); let ib=inertia(b); let t1=c.t1.xyz; let t2=c.t2.xyz;
    let a1=cross(c.ca.xyz,t1); let a2=cross(c.ca.xyz,t2);
    let bt1=cross(c.cb.xyz,t1); let bt2=cross(c.cb.xyz,t2);
    let mm=a.mass.x+b.mass.x;
    let kxx=mm+dot(a1,ia*a1)+dot(bt1,ib*bt1); let kxy=dot(a1,ia*a2)+dot(bt1,ib*bt2); let kyy=mm+dot(a2,ia*a2)+dot(bt2,ib*bt2);
    c.tm=vec4f(kxx,kxy,kyy,0);
    c.friction=vec4f(dot(c.storedF.xyz,t1),dot(c.storedF.xyz,t2),reciprocal(dot(n,(ia+ib)*n)),c.storedF.w);
    c.rolling=c.storedR;
    contacts[i]=c;
}
fn warmContact(i: u32) {
    let c=contacts[i]; if c.ids.w==0u { return; }
    let a=bodies[c.ids.x]; let b=bodies[c.ids.y]; let ia=inertia(a); let ib=inertia(b);
    var va=a.v.xyz; var vb=b.v.xyz; var wa=a.w.xyz; var wb=b.w.xyz;
    for(var k=0u;k<c.ids.w;k++) {
        let cp=c.points[k]; let p=cp.impulse.x*c.normal.xyz;
        va-=a.mass.x*p; vb+=b.mass.x*p; wa-=ia*cross(cp.ra.xyz,p); wb+=ib*cross(cp.rb.xyz,p);
    }
    let p=c.friction.x*c.t1.xyz+c.friction.y*c.t2.xyz;
    let angular=c.friction.w*c.normal.xyz+c.rolling.xyz;
    va-=a.mass.x*p; vb+=b.mass.x*p;
    wa-=ia*(cross(c.ca.xyz,p)+angular); wb+=ib*(cross(c.cb.xyz,p)+angular);
    saveVelocity(c.ids.x,va,wa); saveVelocity(c.ids.y,vb,wb);
}
fn solveContact(i: u32,useBias: bool) {
    var c=contacts[i]; if c.ids.w==0u { return; }
    let a=bodies[c.ids.x]; let b=bodies[c.ids.y]; let ia=inertia(a); let ib=inertia(b);
    var va=a.v.xyz; var vb=b.v.xyz; var wa=a.w.xyz; var wb=b.w.xyz;
    let n=c.normal.xyz; var total=0.0; var lever=0.0;
    let ss=select(soft(30.0,10.0),soft(60.0,5.0),a.mass.x==0.0||b.mass.x==0.0);
    for(var k=0u;k<c.ids.w;k++) {
        var cp=c.points[k];
        let s=dot(b.dp.xyz-a.dp.xyz+rotate(b.dq,cp.rb.xyz)-rotate(a.dq,cp.ra.xyz),n)+cp.ra.w;
        var bias=0.0; var ms=1.0; var isc=0.0;
        if s>0.0 { bias=s/h; } else if useBias { bias=max(ss.y*ss.x*s,-3.0); ms=ss.y; isc=ss.z; }
        let speed=dot(vb+cross(wb,cp.rb.xyz)-va-cross(wa,cp.ra.xyz),n);
        let old=cp.impulse.x; let impulse=max(old-cp.rb.w*(ms*speed+bias)-isc*old,0.0);
        // The total counts relax and restitution impulses only, as Box3D's.
        cp.impulse.x=impulse; if !useBias { cp.impulse.y+=impulse; }
        total+=impulse; lever+=cp.impulse.w*impulse;
        let p=(impulse-old)*n;
        va-=a.mass.x*p; vb+=b.mass.x*p; wa-=ia*cross(cp.ra.xyz,p); wb+=ib*cross(cp.rb.xyz,p);
        c.points[k]=cp;
    }
    if !useBias {
        let friction=c.material.x; let rollingResistance=c.material.y;
        if rollingResistance>0.0 {
            let old=c.rolling.xyz; var impulse=old-inverse(ia+ib)*(wb-wa);
            let maxImpulse=rollingResistance*total;
            if dot(impulse,impulse)>maxImpulse*maxImpulse+1.1920929e-7 { impulse*=maxImpulse/(length(impulse)+1.1920929e-7); }
            c.rolling=vec4f(impulse,0); let delta=impulse-old; wa-=ia*delta; wb+=ib*delta;
        }
        let twistMax=friction*lever; let oldTwist=c.friction.w;
        c.friction.w=clamp(oldTwist-c.friction.z*dot(n,wb-wa),-twistMax,twistMax);
        let twist=(c.friction.w-oldTwist)*n; wa-=ia*twist; wb+=ib*twist;
        let vr=vb+cross(wb,c.cb.xyz)-va-cross(wa,c.ca.xyz);
        let speed=vec2f(dot(vr,c.t1.xyz),dot(vr,c.t2.xyz));
        let old=c.friction.xy;
        var impulse=old-solve2(c.tm.x,c.tm.y,c.tm.z,speed);
        let cap=friction*total; if dot(impulse,impulse)>cap*cap { impulse*=cap/(length(impulse)+1.1920929e-7); }
        c.friction=vec4f(impulse,c.friction.zw);
        let delta=impulse-old; let p=delta.x*c.t1.xyz+delta.y*c.t2.xyz;
        va-=a.mass.x*p; vb+=b.mass.x*p; wa-=ia*cross(c.ca.xyz,p); wb+=ib*cross(c.cb.xyz,p);
    }
    contacts[i]=c; saveVelocity(c.ids.x,va,wa); saveVelocity(c.ids.y,vb,wb);
}
fn restituteContact(i: u32) {
    var c=contacts[i]; if c.ids.w==0u { return; }
    let a=bodies[c.ids.x]; let b=bodies[c.ids.y];
    let restitution=c.material.z; if restitution==0.0 { return; }
    let ia=inertia(a); let ib=inertia(b);
    var va=a.v.xyz; var vb=b.v.xyz; var wa=a.w.xyz; var wb=b.w.xyz;
    for(var k=0u;k<c.ids.w;k++) {
        var cp=c.points[k]; if cp.impulse.z > -1.0 || cp.impulse.y==0.0 { continue; }
        let speed=dot(vb+cross(wb,cp.rb.xyz)-va-cross(wa,cp.ra.xyz),c.normal.xyz);
        let old=cp.impulse.x; cp.impulse.x=max(old-cp.rb.w*(speed+restitution*cp.impulse.z),0.0);
        let delta=cp.impulse.x-old; cp.impulse.y+=delta;
        let p=delta*c.normal.xyz;
        va-=a.mass.x*p; vb+=b.mass.x*p; wa-=ia*cross(cp.ra.xyz,p); wb+=ib*cross(cp.rb.xyz,p);
        c.points[k]=cp;
    }
    contacts[i]=c; saveVelocity(c.ids.x,va,wa); saveVelocity(c.ids.y,vb,wb);
}
fn coloredContact(lane: u32) -> u32 {
    if dynamicContacts {
        let world=lane/contactColorBound; let k=lane%contactColorBound;
        if (world+1u)*contactsPerWorld>arrayLength(&contacts) { return 0xffffffffu; }
        let start=contactIndexBase(world,color);
        if k>=contactIndex[start] { return 0xffffffffu; }
        return contactIndex[start+1u+k];
    }
    if lane<arrayLength(&contacts) && contacts[lane].ids.z==color { return lane; }
    return 0xffffffffu;
}
@compute @workgroup_size(64) fn warmContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=coloredContact(id.x); if i!=0xffffffffu { warmContact(i); }
}
@compute @workgroup_size(64) fn solveContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=coloredContact(id.x); if i!=0xffffffffu { solveContact(i,true); }
}
@compute @workgroup_size(64) fn relaxContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=coloredContact(id.x); if i!=0xffffffffu { solveContact(i,false); }
}
@compute @workgroup_size(64) fn restitutionContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=coloredContact(id.x); if i!=0xffffffffu { restituteContact(i); }
}
@compute @workgroup_size(64) fn storeContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i>=arrayLength(&contacts) { return; }
    var c=contacts[i];
    contacts[i].storedF=vec4f(c.friction.x*c.t1.xyz+c.friction.y*c.t2.xyz,c.friction.w); contacts[i].storedR=c.rolling;
    for(var k=0u;k<c.ids.w;k++) { contacts[i].points[k].stored.x=c.points[k].impulse.x; }
}
`;
