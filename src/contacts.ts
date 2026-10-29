// Derived from Box3D manifold.c, distance.c and contact_solver.c and Shallot
// contact_wide.rs. Copyright (c) 2026 Erin Catto. MIT: ../LICENSE-BOX3D.
export const CONTACT_FLOATS = 76;
export const contacts = /* wgsl */ `
struct Point {
    ra: vec4f, rb: vec4f,
    impulse: vec4f, // normal, total normal, incoming speed, lever arm
    stored: vec4f, // persisted normal impulse, feature id
}
struct Contact {
    ids: vec4u, // endpoints, color, point count
    normal: vec4f, t1: vec4f, t2: vec4f,
    ca: vec4f, cb: vec4f, tm: vec4f,
    friction: vec4f, // tangent impulse xy, twist mass, twist impulse
    rolling: vec4f,
    storedF: vec4f, storedR: vec4f,
    points: array<Point,2>,
}
@group(0) @binding(2) var<storage,read_write> contacts: array<Contact>;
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
fn pointSegment(a: vec3f,b: vec3f,p: vec3f) -> vec3f {
    let d=b-a; return a+clamp(dot(p-a,d)/dot(d,d),0.0,1.0)*d;
}
fn segmentDistance(p: vec3f,q: vec3f,r: vec3f,s: vec3f) -> mat2x3f {
    let d1=q-p; let d2=s-r; let v=p-r;
    let a=dot(d1,d1); let e=dot(d2,d2); let b=dot(d1,d2);
    let c=dot(d1,v); let f=dot(d2,v);
    let den=a*e-b*b; var u=0.0;
    if den > 1.17549435e-35 { u=clamp((b*f-c*e)/den,0.0,1.0); }
    var t=(b*u+f)/e;
    if t<0.0 { t=0.0; u=clamp(-c/a,0.0,1.0); }
    else if t>1.0 { t=1.0; u=clamp((b-c)/a,0.0,1.0); }
    return mat2x3f(p+u*d1,r+t*d2);
}
fn perpendicular(n: vec3f) -> vec3f {
    if abs(n.x)>0.5 { return unit(vec3f(n.y,-n.x,0)); }
    return unit(vec3f(0,n.z,-n.y));
}
fn preparePoint(c: Contact, point: vec3f, separation: f32, feature: f32, a: Body, b: Body) -> Point {
    var p: Point;
    let ra=point-a.p.xyz; let rb=point-b.p.xyz; let n=c.normal.xyz;
    let an=cross(ra,n); let bn=cross(rb,n);
    p.ra=vec4f(ra,separation-dot(rb-ra,n));
    p.rb=vec4f(rb,reciprocal(a.mass.x+b.mass.x+dot(an,inertia(a)*an)+dot(bn,inertia(b)*bn)));
    var old=0.0;
    for(var i=0u;i<c.ids.w;i++) {
        if c.points[i].stored.y==feature { old=c.points[i].stored.x; }
    }
    p.impulse=vec4f(old,0,dot(n,b.v.xyz+cross(b.w.xyz,rb)-a.v.xyz-cross(a.w.xyz,ra)),0);
    p.stored=vec4f(old,feature,separation,0);
    return p;
}
@compute @workgroup_size(64) fn prepareContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i>=arrayLength(&contacts) { return; }
    var c=contacts[i]; let old=c;
    let a=bodies[c.ids.x]; let b=bodies[c.ids.y];
    let b1=b.p.xyz+rotate(b.q,b.cap1.xyz-b.center.xyz);
    let b2=b.p.xyz+rotate(b.q,b.cap2.xyz-b.center.xyz);
    var n=vec3f(0); var count=0u;
    var positions: array<vec3f,2>; var separations: array<f32,2>; var features: array<f32,2>;
    if a.mass.x==0.0 {
        // The ground hull is a box; this bounded scene reaches only its top face.
        // Transform capsule endpoints into the box frame and clip its face's side planes.
        let p=rotate(conjugate(a.q),b1-a.p.xyz);
        let q=rotate(conjugate(a.q),b2-a.p.xyz);
        let ext=a.cap1.xyz;
        var segment=Clip(array<vec4f,2>(vec4f(p,0),vec4f(q,65537)),2u);
        segment=clipSegment(segment,X,ext.x); segment=clipSegment(segment,-X,ext.x);
        segment=clipSegment(segment,Z,ext.z); segment=clipSegment(segment,-Z,ext.z);
        let cp=segment.vertices[0].xyz; let cq=segment.vertices[1].xyz;
        if segment.count==2u && min(cp.y,cq.y)-ext.y<=b.cap1.w+0.02 {
            n=rotate(a.q,Y); count=2u;
            let s1=cp.y-ext.y; let s2=cq.y-ext.y;
            positions[0]=a.p.xyz+rotate(a.q,cp-0.5*(b.cap1.w+s1)*Y);
            positions[1]=a.p.xyz+rotate(a.q,cq-0.5*(b.cap1.w+s2)*Y);
            separations[0]=s1-b.cap1.w; separations[1]=s2-b.cap1.w;
            features[0]=segment.vertices[0].w; features[1]=segment.vertices[1].w;
        }
    } else {
        let a1=a.cap1.xyz;
        let a2=a.cap2.xyz;
        let relative=quat(conjugate(a.q),b.q);
        let origin=rotate(conjugate(a.q),b.p.xyz-a.p.xyz)+a.center.xyz;
        let b1=origin+rotate(relative,b.cap1.xyz-b.center.xyz);
        let b2=origin+rotate(relative,b.cap2.xyz-b.center.xyz);
        let result=segmentDistance(a1,a2,b1,b2);
        let offset=result[1]-result[0]; let distance=length(offset);
        let radius=a.cap1.w+b.cap1.w;
        if distance<=radius+0.02 && distance>=0.00005 {
            n=offset/distance; count=1u;
            positions[0]=0.5*(result[0]+a.cap1.w*n+result[1]-b.cap1.w*n);
            // SINGLE and the first endpoint both pack to feature id zero in Box3D.
            separations[0]=distance-radius; features[0]=0.0;
            let ea=unit(a2-a1); let eb=unit(b2-b1);
            if dot(cross(ea,eb),cross(ea,eb))<0.0025 {
                var segment=Clip(array<vec4f,2>(vec4f(b1,0),vec4f(b2,65537)),2u);
                segment=clipSegment(segment,-ea,-dot(ea,a1));
                segment=clipSegment(segment,ea,dot(ea,a2));
                if segment.count==2u {
                    let p=segment.vertices[0].xyz; let q=segment.vertices[1].xyz;
                    let cp=pointSegment(a1,a2,p); let cq=pointSegment(a1,a2,q);
                    let d1=length(p-cp); let d2=length(q-cq);
                    if d1<=radius && d2<=radius && min(d1,d2)>=0.00005 {
                        let n1=(p-cp)/d1; let n2=(q-cq)/d2; n=unit(n1+n2); count=2u;
                        positions[0]=0.5*(p+a.cap1.w*n1+cp-b.cap1.w*n);
                        positions[1]=0.5*(q+a.cap1.w*n2+cq-b.cap1.w*n);
                        separations[0]=d1-radius; separations[1]=d2-radius;
                        features[0]=segment.vertices[0].w; features[1]=segment.vertices[1].w;
                    }
                }
            }
        }
        n=rotate(a.q,n);
        for(var k=0u;k<count;k++) { positions[k]=a.p.xyz+rotate(a.q,positions[k]-a.center.xyz); }
    }
    c.normal=vec4f(n,0); c.t1=vec4f(perpendicular(n),0); c.t2=vec4f(cross(c.t1.xyz,n),0);
    c.ca=vec4f(0); c.cb=vec4f(0); var weight=0.0;
    for(var k=0u;k<count;k++) {
        // Use prior manifold's feature ids to recover normal impulses.
        var source=old; source.normal=c.normal;
        let p=preparePoint(source,positions[k],separations[k],features[k],a,b);
        c.points[k]=p;
        let w=clamp(2.0-separations[k]/0.02,1e-10,1.0);
        c.ca+=vec4f(w*p.ra.xyz,0); c.cb+=vec4f(w*p.rb.xyz,0); weight+=w;
    }
    c.ids.w=count;
    if count==0u { c.storedF=vec4f(0); c.storedR=vec4f(0); contacts[i]=c; return; }
    c.ca/=weight; c.cb/=weight;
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
        cp.impulse.x=impulse; cp.impulse.y+=impulse;
        total+=impulse; lever+=cp.impulse.w*impulse;
        let p=(impulse-old)*n;
        va-=a.mass.x*p; vb+=b.mass.x*p; wa-=ia*cross(cp.ra.xyz,p); wb+=ib*cross(cp.rb.xyz,p);
        c.points[k]=cp;
    }
    if !useBias {
        let friction=sqrt(a.material.x*b.material.x);
        let rollingResistance=max(a.material.y,b.material.y)*max(a.cap1.w,b.cap1.w);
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
    let restitution=max(a.material.z,b.material.z); if restitution==0.0 { return; }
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
@compute @workgroup_size(64) fn warmContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i<arrayLength(&contacts) && contacts[i].ids.z==color { warmContact(i); }
}
@compute @workgroup_size(64) fn solveContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i<arrayLength(&contacts) && contacts[i].ids.z==color { solveContact(i,true); }
}
@compute @workgroup_size(64) fn relaxContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i<arrayLength(&contacts) && contacts[i].ids.z==color { solveContact(i,false); }
}
@compute @workgroup_size(64) fn restitutionContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i<arrayLength(&contacts) && contacts[i].ids.z==color { restituteContact(i); }
}
@compute @workgroup_size(64) fn storeContacts(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i>=arrayLength(&contacts) { return; }
    var c=contacts[i];
    c.storedF=vec4f(c.friction.x*c.t1.xyz+c.friction.y*c.t2.xyz,c.friction.w); c.storedR=c.rolling;
    for(var k=0u;k<c.ids.w;k++) { c.points[k].stored.x=c.points[k].impulse.x; }
    contacts[i]=c;
}
`;
