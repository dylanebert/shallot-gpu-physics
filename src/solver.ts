// Derived from Box3D joint.c, prismatic_joint.c, revolute_joint.c,
// spherical_joint.c and solver.c.
// Copyright (c) 2026 Erin Catto. MIT license: ../LICENSE-BOX3D.
// Joint and body stages; all vector constraints remain 3D.
export const solver = /* wgsl */ `
struct Body {
    p: vec4f, q: vec4f, v: vec4f, w: vec4f,
    dp: vec4f, dq: vec4f,
    mass: vec4f, // inverse mass in x; remaining lanes reserved
    ix: vec4f, iy: vec4f, iz: vec4f,
    localX: vec4f, localY: vec4f, localZ: vec4f, center: vec4f,
    torque: vec4f, // world N·m held over every substep of the step
    origin: vec4f, // Box3D's stored body origin, from b3FinalizeBodiesTask; read wherever Box3D reads it
    reserved1: vec4f,
}
struct Joint {
    ids: vec4u, // endpoints, kind (0 prismatic, 1 revolute, 2 spherical, 3 filter), color
    anchorA: vec4f, anchorB: vec4f,
    localQA: vec4f, localQB: vec4f,
    qa: vec4f, qb: vec4f, ra: vec4f, rb: vec4f, dc: vec4f,
    linear: vec4f, angular: vec4f,
    axisX: vec4f, axisY: vec4f,
    options: vec4f, // spring hertz, damping, max motor torque, enabled
    limits: vec4f, // lower twist, upper twist, cone, unused
    spring: vec4f, motor: vec4f, bounds: vec4f,
    axisZ: vec4f, swingAxis: vec4f, twistAxis: vec4f,
    goal: vec4f, // spherical spring rotation of frame B relative to frame A
}
@group(0) @binding(0) var<storage, read_write> bodies: array<Body>;
@group(0) @binding(1) var<storage, read_write> joints: array<Joint>;
@group(0) @binding(3) var<storage, read_write> forces: array<f32>;
override bodiesPerWorld: u32;
override forceBody: u32;
override gravityX: f32;
override gravityY: f32;
override gravityZ: f32;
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
    if d <= 1.17549435e-35 { return vec2f(0); }
    let inv = 1.0/d;
    return vec2f(inv*yy*b.x-inv*xy*b.y,-inv*xy*b.x+inv*xx*b.y);
}
fn reciprocal(x: f32) -> f32 { if x>0.0 { return 1.0/x; } return 0.0; }
fn unit(v: vec3f) -> vec3f { let m = length(v); if m>0.0 { return v/m; } return vec3f(0); }
fn capped(v: vec3f, cap: f32) -> vec3f { let m=length(v); if m>cap { return v*(cap/m); } return v; }
// b3Atan2: Box3D's minimax approximation, not the platform atan2.
fn atan2b(y: f32, x: f32) -> f32 {
    if x==0.0 && y==0.0 { return 0.0; }
    let ax=abs(x); let ay=abs(y); let a=min(ay,ax)/max(ay,ax);
    let s=a*a; let c=s*a; let q=s*s;
    var r=0.024840285*q+0.18681418; let t=-0.094097948*q-0.33213072;
    r=r*s+t; r=r*c+a;
    if ay>ax { r=1.57079637-r; }
    if x<0.0 { r=3.14159274-r; }
    if y<0.0 { r=-r; }
    return r;
}
fn twist(q: vec4f) -> f32 { let sign=select(1.0,-1.0,q.w<0.0); return 2.0*atan2b(sign*q.z,sign*q.w); }
fn limitImpulse(c: f32, speed: f32, mass: f32, old: f32, useBias: bool) -> f32 {
    var s=vec3f(0,1,0); var bias=0.0;
    if c>0.0 { bias=c/h; } else if useBias { s=softness(); bias=s.x*c; }
    return max(old-s.y*mass*(speed+bias)-s.z*old,0.0)-old;
}
fn softness() -> vec3f { return soft(60.0,2.0); }
fn soft(hertz: f32, damping: f32) -> vec3f {
    let omega = 2.0 * 3.14159265359 * hertz;
    let a1 = 2.0*damping + h*omega;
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
    let m = r*mat3x3f(b.localX.xyz,b.localY.xyz,b.localZ.xyz)*transpose(r);
    bodies[i].ix = vec4f(m[0],0); bodies[i].iy = vec4f(m[1],0); bodies[i].iz = vec4f(m[2],0);
    bodies[i].dp = vec4f(0); bodies[i].dq = vec4f(0,0,0,1);
}
@compute @workgroup_size(64) fn prepareJoints(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x; if i >= arrayLength(&joints) { return; }
    var j = joints[i]; if j.ids.z == 3u { return; }
    let a = bodies[j.ids.x]; let b = bodies[j.ids.y];
    j.qa = quat(a.q,j.localQA); j.qb = quat(b.q,j.localQB);
    j.ra = vec4f(rotate(a.q,j.anchorA.xyz-a.center.xyz),0); j.rb = vec4f(rotate(b.q,j.anchorB.xyz-b.center.xyz),0);
    j.dc = vec4f(b.p.xyz-a.p.xyz,0);
    let rel = quat(conjugate(j.qa),j.qb);
    j.axisX = vec4f(0.5*rotate(j.qa,rel.w*X+cross(rel.xyz,X)),0);
    j.axisY = vec4f(0.5*rotate(j.qa,rel.w*Y+cross(rel.xyz,Y)),0);
    let sum = inertia(a)+inertia(b);
    let az = rotate(j.qa,Z); let bz = rotate(j.qb,Z);
    let swing = unit(cross(az,bz));
    let jac = az + sqrt(dot(rel.xy,rel.xy)/dot(rel.zw,rel.zw))*cross(swing,az);
    j.axisZ = vec4f(az,reciprocal(dot(az,sum*az)));
    j.swingAxis = vec4f(swing,reciprocal(dot(swing,sum*swing)));
    j.twistAxis = vec4f(jac,reciprocal(dot(jac,sum*jac)));
    joints[i] = j;
}
@compute @workgroup_size(64) fn velocities(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x; if i >= arrayLength(&bodies) { return; }
    if bodies[i].mass.x > 0.0 {
        bodies[i].v += vec4f(h * vec3f(gravityX, gravityY, gravityZ), 0);
        if i % bodiesPerWorld == forceBody {
            bodies[i].v.x += h * bodies[i].mass.x * forces[i / bodiesPerWorld];
        }
    }
    if bodies[i].mass.x == 0.0 { return; }
    bodies[i].w += vec4f(h * (inertia(bodies[i]) * bodies[i].torque.xyz), 0);
    let b = bodies[i];
    let q = quat(b.dq,b.q);
    let il = inverse(mat3x3f(b.localX.xyz,b.localY.xyz,b.localZ.xyz));
    // b3UpdateIsotropicInertia: no gyroscopic torque within Shallot's default tolerance of 0.2.
    let mean = (il[0].x+il[1].y+il[2].z)/3.0;
    let d = vec3f(il[0].x,il[1].y,il[2].z)-mean;
    let deviation = dot(d,d)+2.0*(il[1].x*il[1].x+il[2].x*il[2].x+il[2].y*il[2].y);
    if 2.0*deviation <= 3.0*0.2*0.2*mean*mean { return; }
    let omega = rotate(conjugate(q),b.w.xyz);
    let iw = il*omega;
    let residual = h*cross(omega,iw);
    let jacobian = il+h*(skew(omega)*il-skew(iw));
    bodies[i].w = vec4f(rotate(q,omega-inverse(jacobian)*residual),0);
}
fn warm(i: u32) {
    let j = joints[i]; if j.ids.z == 3u { return; }
    let a = bodies[j.ids.x]; let b = bodies[j.ids.y];
    let ia = inertia(a); let ib = inertia(b);
    let ra = rotate(a.dq,j.ra.xyz); let rb = rotate(b.dq,j.rb.xyz);
    var p: vec3f; var la: vec3f; var lb: vec3f;
    if j.ids.z == 0u {
        let d = b.dp.xyz-a.dp.xyz+j.dc.xyz+(rb-ra);
        let py = rotate(a.dq,rotate(j.qa,Y)); let pz = rotate(a.dq,rotate(j.qa,Z));
        let px = rotate(a.dq,rotate(j.qa,X));
        let axial = j.bounds.x-j.bounds.y;
        p = axial*px+j.linear.x*py+j.linear.y*pz;
        la = axial*cross(ra+d,px)+j.linear.x*cross(ra+d,py)+j.linear.y*cross(ra+d,pz)+j.angular.xyz;
        lb = axial*cross(rb,px)+j.linear.x*cross(rb,py)+j.linear.y*cross(rb,pz)+j.angular.xyz;
    } else {
        p = j.linear.xyz;
        var angular = j.angular.x*j.axisX.xyz+j.angular.y*j.axisY.xyz;
        if j.ids.z == 2u {
            angular = j.spring.xyz+j.motor.xyz-j.bounds.z*j.swingAxis.xyz+(j.bounds.x-j.bounds.y)*j.twistAxis.xyz;
        } else {
            angular += (j.spring.x+j.motor.x+j.bounds.x-j.bounds.y)*j.axisZ.xyz;
        }
        la = cross(ra,p)+angular; lb = cross(rb,p)+angular;
    }
    saveVelocity(j.ids.x,a.v.xyz-a.mass.x*p,a.w.xyz-ia*la);
    saveVelocity(j.ids.y,b.v.xyz+b.mass.x*p,b.w.xyz+ib*lb);
}
fn solve(i: u32, useBias: bool) {
    var j = joints[i]; if j.ids.z == 3u { return; }
    let a = bodies[j.ids.x]; let b = bodies[j.ids.y];
    let ia = inertia(a); let ib = inertia(b); let isum = ia+ib;
    var va = a.v.xyz; var vb = b.v.xyz; var wa = a.w.xyz; var wb = b.w.xyz;
    let ra = rotate(a.dq,j.ra.xyz); let rb = rotate(b.dq,j.rb.xyz);
    let qa = quat(a.dq,j.qa); var qb = quat(b.dq,j.qb);
    let cs = select(vec3f(0,1,0),softness(),useBias);
    let mm = a.mass.x+b.mass.x;
    if j.ids.z == 0u {
        if j.options.w != 0.0 {
            let d = b.dp.xyz-a.dp.xyz+j.dc.xyz+(rb-ra);
            let axis = rotate(a.dq,rotate(j.qa,X));
            let ax = cross(ra+d,axis); let bx = cross(rb,axis);
            let mass = reciprocal(mm+dot(ax,ia*ax)+dot(bx,ib*bx));
            let translation = dot(d,axis);
            let speculative = 0.25*(j.limits.y-j.limits.x);
            for (var side=0u; side<2u; side++) {
                let sign = select(1.0,-1.0,side==1u);
                let c = select(translation-j.limits.x,j.limits.y-translation,side==1u);
                if c < speculative {
                    let speed = sign*dot(vb+cross(wb,rb)-va-cross(wa,ra+d),axis);
                    let delta = limitImpulse(c,speed,mass,j.bounds[side],useBias);
                    j.bounds[side] += delta;
                    let impulse = sign*delta;
                    va -= a.mass.x*impulse*axis; vb += b.mass.x*impulse*axis;
                    wa -= impulse*(ia*ax); wb += impulse*(ib*bx);
                } else { j.bounds[side] = 0.0; }
            }
        }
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
        if j.options.w != 0.0 {
            let ss = soft(j.options.x,j.options.y);
            let rotationMass = inverse(isum);
            if j.ids.z == 2u {
                // b3DeltaQuatToRotation(rel, target), negated and rotated by qa.
                let source = select(rel,-rel,dot(rel,j.goal)<0.0);
                let rotation = 2.0*quat(j.goal-source,conjugate(source)).xyz;
                let c = -rotate(qa,rotation);
                let impulse = -ss.y*(rotationMass*(wb-wa+ss.x*c))-ss.z*j.spring.xyz;
                j.spring = vec4f(j.spring.xyz+impulse,0);
                wa -= ia*impulse; wb += ib*impulse;
                let old = j.motor.xyz;
                let total = capped(old-rotationMass*(wb-wa),h*j.options.z);
                let delta = total-old; j.motor = vec4f(total,0);
                wa -= ia*delta; wb += ib*delta;
            } else {
                let axis = j.axisZ.xyz;
                let impulse = -ss.y*j.axisZ.w*(dot(wb-wa,axis)+ss.x*twist(rel))-ss.z*j.spring.x;
                j.spring.x += impulse;
                wa -= impulse*(ia*axis); wb += impulse*(ib*axis);
                let old = j.motor.x;
                j.motor.x = clamp(old-j.axisZ.w*dot(wb-wa,axis),-h*j.options.z,h*j.options.z);
                let delta = j.motor.x-old;
                wa -= delta*(ia*axis); wb += delta*(ib*axis);
            }
            let axis = select(j.axisZ,j.twistAxis,j.ids.z==2u);
            let angle = twist(rel);
            let dl = limitImpulse(angle-j.limits.x,dot(wb-wa,axis.xyz),axis.w,j.bounds.x,useBias);
            j.bounds.x += dl; wa -= dl*(ia*axis.xyz); wb += dl*(ib*axis.xyz);
            let du = limitImpulse(j.limits.y-angle,dot(wa-wb,axis.xyz),axis.w,j.bounds.y,useBias);
            j.bounds.y += du; wa += du*(ia*axis.xyz); wb -= du*(ib*axis.xyz);
            if j.ids.z == 2u {
                let angle = 2.0*atan2b(length(rel.xy),length(rel.zw));
                let axis = j.swingAxis;
                let ds = limitImpulse(j.limits.z-angle,dot(wa-wb,axis.xyz),axis.w,j.bounds.z,useBias);
                j.bounds.z += ds; wa += ds*(ia*axis.xyz); wb -= ds*(ib*axis.xyz);
            }
        }
        if j.ids.z == 1u {
            let px = 0.5*rotate(qa,rel.w*X+cross(rel.xyz,X));
            let py = 0.5*rotate(qa,rel.w*Y+cross(rel.xyz,Y));
            j.axisX = vec4f(px,0); j.axisY = vec4f(py,0);
            let wr = wb-wa;
            let sol = solve2(dot(px,isum*px),dot(px,isum*py),dot(py,isum*py),vec2f(dot(wr,px),dot(wr,py))+cs.x*rel.xy);
            let impulse = -cs.y*sol-cs.z*j.angular.xy;
            j.angular = vec4f(j.angular.xy+impulse,0,0);
            let angular = impulse.x*px+impulse.y*py;
            wa -= ia*angular; wb += ib*angular;
        }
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
// Each scene supplies colors. Color barriers separate writes to shared bodies.
override color: u32;
override jointsPerWorld: u32;
override colorJointCount: u32;
override colorJointOffset: u32;
fn coloredJoint(lane: u32) -> u32 {
    let world = lane / colorJointCount;
    return world*jointsPerWorld+jointOrder[colorJointOffset+lane%colorJointCount];
}
@compute @workgroup_size(64) fn warmStage(@builtin(global_invocation_id) id: vec3u) { let i=coloredJoint(id.x); if i<arrayLength(&joints) { warm(i); } }
@compute @workgroup_size(64) fn solveStage(@builtin(global_invocation_id) id: vec3u) { let i=coloredJoint(id.x); if i<arrayLength(&joints) { solve(i,true); } }
@compute @workgroup_size(64) fn relaxStage(@builtin(global_invocation_id) id: vec3u) { let i=coloredJoint(id.x); if i<arrayLength(&joints) { solve(i,false); } }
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
    var b = bodies[i];
    b.p += b.dp;
    b.q = normalize(quat(b.dq,b.q));
    b.origin = vec4f(b.p.xyz-rotateVector(b.q,b.center.xyz),0);
    bodies[i] = b;
}
`;
