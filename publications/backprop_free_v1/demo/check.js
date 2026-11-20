// Equation fixtures; execute with `node demo/check.js` from the release root.
const assert=require('node:assert/strict');
require('./math.js');const m=globalThis.HFDDemo;
let r=m.measurement(1,.3);assert(Math.abs(r.exactDescent+2)<1e-12);assert(Math.abs(r.probeDescent+2.09)<1e-12);
let rows=m.filters([1,-1],.5,.5);assert.equal(rows[0].C,.5);assert.equal(rows[0].S,.125);assert.equal(rows[0].rawS,.5);assert.equal(rows[1].C,-.25);assert.equal(rows[1].S,.09375);
let a=m.observe([0,0],[1,.5],0);assert.deepEqual(a.before,[0,0]);assert.deepEqual(a.after,[1,0]);a=m.observe(a.after,[1,.5],Math.PI/2);assert(Math.abs(a.after[0]-1)<1e-12);assert(Math.abs(a.after[1]-.5)<1e-12);
let c=m.stateCost(512,7,64,10);assert.equal(c.parameters,3154442);assert.equal(c.probeCalls,65);assert.equal(c.suffixTraversals,21);assert.equal(c.hfdPriorBytes,143360);
require('./evidence.js');
for(const r of HFD_EVIDENCE.runs){assert.equal(r.curve.length,50);assert(r.curve.every(p=>Number.isFinite(p.evaluation_accuracy)));assert.equal(r.curve.at(-1).evaluation_accuracy,r.final_accuracy);}
console.log('PASS: scalar probe sign/radius, updated-C scale, prior ordering, counts, and recorded final-epoch curves.');
