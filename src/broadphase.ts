// Derived from Box3D broad_phase.c, constraint_graph.c, id_pool.c, shape.c, solver.c and
// physics_world.c. Copyright (c) 2026 Erin Catto. MIT license: ../LICENSE-BOX3D.
//
// Contact lifecycle as Box3D runs it, one serial lane per world: fat AABBs, pair creation in
// pair-key order with recycled contact ids, and graph coloring as contacts begin and stop
// touching, processed in contact id order.
export const BROAD_HEADER = 28;
export const broadStride = (shapes: number, contacts: number) =>
    BROAD_HEADER + 8 * shapes + 2 * contacts;
export const NO_ID = 0xffffffff;
export const broadphase = /* wgsl */ `
// Per world: next contact id, free id count, overflow flag, pad; 24 color body masks;
// fat AABBs per shape (lower, pad, upper, pad); free id stack; contact id to row.
// A contact row's shapes.z flags: 1 exists, 2 touching, 4 disjoint, 8 began, 16 stopped.
@group(0) @binding(5) var<storage,read_write> broad: array<u32>;
override shapesPerWorld: u32 = 1u;
override contactsPerWorld: u32 = 1u;
override dynamicContacts: bool = false;
// Per world/color: count followed by at most one row per dynamic body.
@group(0) @binding(6) var<storage,read_write> contactIndex: array<u32>;
override contactColorBound: u32 = 1u;
fn contactIndexBase(world: u32, c: u32) -> u32 {
    return (world*23u+c)*(contactColorBound+1u);
}
const NONE = 0xffffffffu;
const SPECULATIVE = 0.02;
fn broadBase(world: u32) -> u32 { return world*(${BROAD_HEADER}u+8u*shapesPerWorld+2u*contactsPerWorld); }
fn fatLower(base: u32, s: u32) -> vec3f {
    let o = base+${BROAD_HEADER}u+8u*s; return bitcast<vec3f>(vec3u(broad[o],broad[o+1u],broad[o+2u]));
}
fn fatUpper(base: u32, s: u32) -> vec3f {
    let o = base+${BROAD_HEADER}u+8u*s+4u; return bitcast<vec3f>(vec3u(broad[o],broad[o+1u],broad[o+2u]));
}
fn fatOverlap(base: u32, s1: u32, s2: u32) -> bool {
    let l1=fatLower(base,s1); let u1=fatUpper(base,s1); let l2=fatLower(base,s2); let u2=fatUpper(base,s2);
    return !(any(u1<l2) || any(l1>u2));
}
fn clearState(i: u32) {
    contacts[i].ids.z=NONE; contacts[i].ids.w=0u;
    contacts[i].storedF=vec4f(0); contacts[i].storedR=vec4f(0);
    contacts[i].material.w=0.0; contacts[i].normal.w=0.0;
}
// b3UpdateBroadPhasePairs: a pair begins when fat AABBs overlap, in pair-key order.
@compute @workgroup_size(64) fn updatePairs(@builtin(global_invocation_id) id: vec3u) {
    let w=id.x; if (w+1u)*contactsPerWorld>arrayLength(&contacts) { return; }
    let base=broadBase(w); let stack=base+${BROAD_HEADER}u+8u*shapesPerWorld; let rows=stack+contactsPerWorld;
    for (var r=0u; r<contactsPerWorld; r++) {
        let i=w*contactsPerWorld+r;
        if (contacts[i].shapes.z & 1u)!=0u || !fatOverlap(base,contacts[i].shapes.x,contacts[i].shapes.y) { continue; }
        var cid: u32;
        if broad[base+1u]>0u { broad[base+1u]-=1u; cid=broad[stack+broad[base+1u]]; }
        else { cid=broad[base]; broad[base]+=1u; }
        broad[rows+cid]=r;
        clearState(i); contacts[i].shapes.z=1u; contacts[i].shapes.w=cid;
    }
}
fn releaseColor(base: u32, i: u32) {
    let color=contacts[i].ids.z;
    if color<23u {
        let world=contacts[i].ids.x/bodiesPerWorld;
        let mask=(1u<<(contacts[i].ids.x-world*bodiesPerWorld))|(1u<<(contacts[i].ids.y-world*bodiesPerWorld));
        broad[base+4u+color]&=~mask;
    }
    contacts[i].ids.z=NONE;
}
// b3AddContactToGraph: dynamic pairs take the first free of colors 0-19; a static pair takes
// the last free of colors 22-1 for its dynamic body; otherwise Box3D's serial overflow.
fn assignColor(base: u32, i: u32) {
    let a=contacts[i].ids.x; let b=contacts[i].ids.y; let world=a/bodiesPerWorld;
    let ba=1u<<(a-world*bodiesPerWorld); let bb=1u<<(b-world*bodiesPerWorld);
    let dynamicA=bodies[a].mass.x>0.0; let dynamicB=bodies[b].mass.x>0.0;
    var color=23u;
    if dynamicA && dynamicB {
        for (var k=0u; k<20u; k++) {
            if (broad[base+4u+k]&(ba|bb))==0u { broad[base+4u+k]|=ba|bb; color=k; break; }
        }
    } else {
        let bit=select(bb,ba,dynamicA);
        for (var k=22u; k>=1u; k--) {
            if (broad[base+4u+k]&bit)==0u { broad[base+4u+k]|=bit; color=k; break; }
        }
    }
    if color==23u { broad[base+2u]=1u; }
    contacts[i].ids.z=color;
}
// Box3D's contact state changes after collision, in contact id order.
@compute @workgroup_size(64) fn updateGraph(@builtin(global_invocation_id) id: vec3u) {
    let w=id.x; if (w+1u)*contactsPerWorld>arrayLength(&contacts) { return; }
    let base=broadBase(w); let stack=base+${BROAD_HEADER}u+8u*shapesPerWorld; let rows=stack+contactsPerWorld;
    for (var cid=0u; cid<broad[base]; cid++) {
        let r=broad[rows+cid]; if r==NONE { continue; }
        let i=w*contactsPerWorld+r; let flags=contacts[i].shapes.z;
        if (flags&4u)!=0u {
            if (flags&2u)!=0u { releaseColor(base,i); }
            broad[stack+broad[base+1u]]=cid; broad[base+1u]+=1u; broad[rows+cid]=NONE;
            clearState(i); contacts[i].shapes.z=0u; contacts[i].shapes.w=NONE;
        } else if (flags&8u)!=0u {
            assignColor(base,i); contacts[i].shapes.z=3u;
        } else if (flags&16u)!=0u {
            releaseColor(base,i); contacts[i].shapes.z=1u;
        }
    }
    for (var c=0u; c<23u; c++) { contactIndex[contactIndexBase(w,c)]=0u; }
    for (var r=0u; r<contactsPerWorld; r++) {
        let i=w*contactsPerWorld+r; let c=contacts[i].ids.z;
        if c<23u && contacts[i].ids.w>0u {
            let start=contactIndexBase(w,c); let count=contactIndex[start];
            // The host checks the bound's premises. Preserve an observable failure if
            // coloring ever violates it, rather than writing into the next list.
            if count>=contactColorBound { broad[base+2u]=1u; continue; }
            contactIndex[start+1u+count]=i; contactIndex[start]=count+1u;
        }
    }
}
fn writeFat(o: u32, lower: vec3f, upper: vec3f) {
    let l=bitcast<vec3u>(lower); let u=bitcast<vec3u>(upper);
    broad[o]=l.x; broad[o+1u]=l.y; broad[o+2u]=l.z; broad[o+4u]=u.x; broad[o+5u]=u.y; broad[o+6u]=u.z;
}
// b3FinalizeBodies: a moved shape's fat AABB is reinflated by its margin once it escapes.
@compute @workgroup_size(64) fn finalizeShapes(@builtin(global_invocation_id) id: vec3u) {
    let i=id.x; let w=i/shapesPerWorld; let s=i%shapesPerWorld;
    if (w+1u)*contactsPerWorld>arrayLength(&contacts) { return; }
    let shape=shapes[s]; let body=bodies[w*bodiesPerWorld+shape.info.x];
    if body.mass.x==0.0 { return; }
    let origin=body.origin.xyz;
    let p1=origin+rotate(body.q,shape.a.xyz); let p2=origin+rotate(body.q,shape.b.xyz);
    let r=vec3f(shape.a.w);
    let lower=min(p1,p2)-r-vec3f(SPECULATIVE); let upper=max(p1,p2)+r+vec3f(SPECULATIVE);
    let base=broadBase(w);
    let fl=fatLower(base,s); let fu=fatUpper(base,s);
    if any(fl>lower) || any(upper>fu) {
        writeFat(base+${BROAD_HEADER}u+8u*s,lower-vec3f(shape.b.w),upper+vec3f(shape.b.w));
    }
}
`;
