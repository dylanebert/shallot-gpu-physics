// Derived from Box3D joint.c, prismatic_joint.c, revolute_joint.c and solver.c.
// Copyright (c) 2026 Erin Catto. MIT license: ../LICENSE.box3d.
// Defaults-only joints: no motors, springs or limits. All vector constraints remain 3D.
export const solver = /* wgsl */ `
struct Body {
    p: vec4f, q: vec4f, v: vec4f, w: vec4f,
    dp: vec4f, dq: vec4f,
    mass: vec4f, // inverse mass, local principal inverse inertias
    ix: vec4f, iy: vec4f, iz: vec4f,
}
struct Joint {
    ids: vec4u, // endpoints, kind (0 prismatic, 1 revolute), color
    anchorA: vec4f, anchorB: vec4f,
    localQA: vec4f, localQB: vec4f,
    qa: vec4f, qb: vec4f, ra: vec4f, rb: vec4f, dc: vec4f,
    linear: vec4f, angular: vec4f,
    axisX: vec4f, axisY: vec4f,
}
@group(0) @binding(0) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(1) var<storage, read_write> joints: array<Joint>;
const h = 1.0 / 240.0;
const X = vec3f(1,0,0);
const Y = vec3f(0,1,0);
const Z = vec3f(0,0,1);
fn quat(a: vec4f, b: vec4f) -> vec4f {
    return vec4f(a.w*b.xyz + b.w*a.xyz + cross(a.xyz,b.xyz), a.w*b.w-dot(a.xyz,b.xyz));
}
fn conjugate(q: vec4f) -> vec4f { return vec4f(-q.xyz,q.w); }
fn rotate(q: vec4f, v: vec3f) -> vec3f {
    return v + 2.0*cross(q.xyz,cross(q.xyz,v)+q.w*v);
}
fn inertia(b: Body) -> mat3x3f { return mat3x3f(b.ix.xyz,b.iy.xyz,b.iz.xyz); }
fn skew(v: vec3f) -> mat3x3f { return mat3x3f(vec3f(0,v.z,-v.y),vec3f(-v.z,0,v.x),vec3f(v.y,-v.x,0)); }
fn inverse(m: mat3x3f) -> mat3x3f {
    let a = cross(m[1],m[2]); let b = cross(m[2],m[0]); let c = cross(m[0],m[1]);
    let d = dot(m[0],a);
    if d == 0.0 { return mat3x3f(vec3f(0),vec3f(0),vec3f(0)); }
    return transpose(mat3x3f(a,b,c)) * (1.0/d);
}
fn solve2(xx: f32, xy: f32, yy: f32, b: vec2f) -> vec2f {
    let d = xx*yy-xy*xy;
    if d == 0.0 { return vec2f(0); }
    return vec2f(yy*b.x-xy*b.y,xx*b.y-xy*b.x)/d;
}
// b3MakeSoft(min(60, .25*inv_h), 2, h).
fn softness() -> vec3f {
    let omega = 2.0 * 3.14159265359 * 60.0;
    let a1 = 4.0 + h*omega;
    let a2 = h*omega*a1;
    let a3 = 1.0/(1.0+a2);
    return vec3f(omega/a1,a2*a3,a3);
}
fn saveVelocity(i: u32, v: vec3f, w: vec3f) {
    if bodies[i].mass.x > 0.0 { bodies[i].v = vec4f(v,0); bodies[i].w = vec4f(w,0); }
}
@compute @workgroup_size(64) fn prepareBodies(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x; if i >= arrayLength(&bodies) { return; }
    let b = bodies[i];
    let r = mat3x3f(rotate(b.q,X),rotate(b.q,Y),rotate(b.q,Z));
    let m = mat3x3f(r[0]*b.mass.y,r[1]*b.mass.z,r[2]*b.mass.w)*transpose(r);
    bodies[i].ix = vec4f(m[0],0); bodies[i].iy = vec4f(m[1],0); bodies[i].iz = vec4f(m[2],0);
    bodies[i].dp = vec4f(0); bodies[i].dq = vec4f(0,0,0,1);
}
@compute @workgroup_size(64) fn prepareJoints(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x; if i >= arrayLength(&joints) { return; }
    var j = joints[i]; let a = bodies[j.ids.x]; let b = bodies[j.ids.y];
    j.qa = quat(a.q,j.localQA); j.qb = quat(b.q,j.localQB);
    j.ra = vec4f(rotate(a.q,j.anchorA.xyz),0); j.rb = vec4f(rotate(b.q,j.anchorB.xyz),0);
    j.dc = vec4f(b.p.xyz-a.p.xyz,0);
    let rel = quat(conjugate(j.qa),j.qb);
    j.axisX = vec4f(0.5*rotate(j.qa,rel.w*X+cross(rel.xyz,X)),0);
    j.axisY = vec4f(0.5*rotate(j.qa,rel.w*Y+cross(rel.xyz,Y)),0);
    joints[i] = j;
}
@compute @workgroup_size(64) fn velocities(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x; if i >= arrayLength(&bodies) { return; }
    if bodies[i].mass.x > 0.0 { bodies[i].v.y += h * -10.0; }
    // The cartpole rotates only about a principal axis: gyroscopic torque is zero.
}
fn warm(i: u32) {
    let j = joints[i]; let a = bodies[j.ids.x]; let b = bodies[j.ids.y];
    let ia = inertia(a); let ib = inertia(b);
    let ra = rotate(a.dq,j.ra.xyz); let rb = rotate(b.dq,j.rb.xyz);
    var p: vec3f; var la: vec3f; var lb: vec3f;
    if j.ids.z == 0u {
        let d = b.dp.xyz-a.dp.xyz+j.dc.xyz+(rb-ra);
        let py = rotate(a.dq,rotate(j.qa,Y)); let pz = rotate(a.dq,rotate(j.qa,Z));
        p = j.linear.x*py+j.linear.y*pz;
        la = j.linear.x*cross(ra+d,py)+j.linear.y*cross(ra+d,pz)+j.angular.xyz;
        lb = j.linear.x*cross(rb,py)+j.linear.y*cross(rb,pz)+j.angular.xyz;
    } else {
        p = j.linear.xyz;
        let angular = j.angular.x*j.axisX.xyz+j.angular.y*j.axisY.xyz;
        la = cross(ra,p)+angular; lb = cross(rb,p)+angular;
    }
    saveVelocity(j.ids.x,a.v.xyz-a.mass.x*p,a.w.xyz-ia*la);
    saveVelocity(j.ids.y,b.v.xyz+b.mass.x*p,b.w.xyz+ib*lb);
}
fn solve(i: u32, useBias: bool) {
    var j = joints[i]; let a = bodies[j.ids.x]; let b = bodies[j.ids.y];
    let ia = inertia(a); let ib = inertia(b); let isum = ia+ib;
    var va = a.v.xyz; var vb = b.v.xyz; var wa = a.w.xyz; var wb = b.w.xyz;
    let ra = rotate(a.dq,j.ra.xyz); let rb = rotate(b.dq,j.rb.xyz);
    let qa = quat(a.dq,j.qa); var qb = quat(b.dq,j.qb);
    let cs = select(vec3f(0,1,0),softness(),useBias);
    let mm = a.mass.x+b.mass.x;
    if j.ids.z == 0u {
        let rel = quat(conjugate(qa),qb);
        // b3DeltaQuatToRotation(rel, identity), negated and rotated by qa.
        let sign = select(1.0,-1.0,rel.w < 0.0);
        let c = rotate(qa,2.0*sign*rel.xyz);
        let angular = -cs.y*(inverse(isum)*(wb-wa+cs.x*c))-cs.z*j.angular.xyz;
        j.angular = vec4f(j.angular.xyz+angular,0);
        wa -= ia*angular; wb += ib*angular;
        let d = b.dp.xyz-a.dp.xyz+j.dc.xyz+(rb-ra);
        let py = rotate(a.dq,rotate(j.qa,Y)); let pz = rotate(a.dq,rotate(j.qa,Z));
        let ay = cross(ra+d,py); let az = cross(ra+d,pz);
        let by = cross(rb,py); let bz = cross(rb,pz);
        let vr = vb+cross(wb,rb)-va-cross(wa,ra+d);
        let cdot = vec2f(dot(py,vr),dot(pz,vr));
        let bias = cs.x*vec2f(dot(py,d),dot(pz,d));
        let sol = solve2(mm+dot(ay,ia*ay)+dot(by,ib*by),dot(ay,ia*az)+dot(by,ib*bz),mm+dot(az,ia*az)+dot(bz,ib*bz),cdot+bias);
        let impulse = -cs.y*sol-cs.z*j.linear.xy;
        j.linear = vec4f(j.linear.xy+impulse,0,0);
        let p = impulse.x*py+impulse.y*pz;
        va -= a.mass.x*p; vb += b.mass.x*p;
        wa -= ia*(impulse.x*ay+impulse.y*az); wb += ib*(impulse.x*by+impulse.y*bz);
    } else {
        if dot(qa,qb) < 0.0 { qb = -qb; }
        let rel = quat(conjugate(qa),qb);
        let px = 0.5*rotate(qa,rel.w*X+cross(rel.xyz,X));
        let py = 0.5*rotate(qa,rel.w*Y+cross(rel.xyz,Y));
        j.axisX = vec4f(px,0); j.axisY = vec4f(py,0);
        let wr = wb-wa;
        let sol = solve2(dot(px,isum*px),dot(px,isum*py),dot(py,isum*py),vec2f(dot(wr,px),dot(wr,py))+cs.x*rel.xy);
        let impulse = -cs.y*sol-cs.z*j.angular.xy;
        j.angular = vec4f(j.angular.xy+impulse,0,0);
        let angular = impulse.x*px+impulse.y*py;
        wa -= ia*angular; wb += ib*angular;
        let cdot = vb+cross(wb,rb)-va-cross(wa,ra);
        let separation = b.dp.xyz-a.dp.xyz+(rb-ra)+j.dc.xyz;
        let sa = skew(ra); let sb = skew(rb);
        let k = -1.0*(sa*(ia*sa)+sb*(ib*sb))+mat3x3f(mm*X,mm*Y,mm*Z);
        let p = -cs.y*(inverse(k)*(cdot+cs.x*separation))-cs.z*j.linear.xyz;
        j.linear = vec4f(j.linear.xyz+p,0);
        va -= a.mass.x*p; vb += b.mass.x*p;
        wa -= ia*cross(ra,p); wb += ib*cross(rb,p);
    }
    joints[i] = j;
    saveVelocity(j.ids.x,va,wa); saveVelocity(j.ids.y,vb,wb);
}
// Two fixed colors, shared across all worlds. Dispatches, not workgroup barriers,
// separate colors because their cart body is shared.
override color: u32;
@compute @workgroup_size(64) fn warmStage(@builtin(global_invocation_id) id: vec3u) { let i=id.x*2u+color; if i<arrayLength(&joints) { warm(i); } }
@compute @workgroup_size(64) fn solveStage(@builtin(global_invocation_id) id: vec3u) { let i=id.x*2u+color; if i<arrayLength(&joints) { solve(i,true); } }
@compute @workgroup_size(64) fn relaxStage(@builtin(global_invocation_id) id: vec3u) { let i=id.x*2u+color; if i<arrayLength(&joints) { solve(i,false); } }
@compute @workgroup_size(64) fn positions(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i>=arrayLength(&bodies) || bodies[i].mass.x==0.0 { return; }
    var b = bodies[i];
    let speed = length(b.v.xyz); if speed > 400.0 { b.v = vec4f(b.v.xyz*(400.0/speed),0); }
    let angularSpeed = length(b.w.xyz); let maxAngularSpeed = 0.25*3.14159265359*60.0;
    if angularSpeed > maxAngularSpeed { b.w = vec4f(b.w.xyz*(maxAngularSpeed/angularSpeed),0); }
    b.dp = vec4f(b.dp.xyz+h*b.v.xyz,0);
    b.dq = normalize(b.dq+quat(vec4f(0.5*h*b.w.xyz,0),b.dq));
    bodies[i] = b;
}
@compute @workgroup_size(64) fn finalize(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; if i>=arrayLength(&bodies) { return; }
    bodies[i].p += bodies[i].dp;
    bodies[i].q = normalize(quat(bodies[i].dq,bodies[i].q));
}
`;
