const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const assert=require('node:assert/strict');
const directory=path.join(__dirname,'dist');
let context;
const messages=[];
const scope={console,require,process,Buffer,__dirname:directory,module:{exports:{}},setTimeout,clearTimeout,performance,WebAssembly,Float32Array,Uint8Array,postMessage:message=>messages.push(message)};
scope.self=scope; scope.location={href:'http://localhost/inference-worker.js'};
scope.importScripts=name=>{scope.Module.wasmBinary=new Uint8Array(fs.readFileSync(path.join(directory,'edge-impulse-standalone.wasm')));vm.runInContext(fs.readFileSync(path.join(directory,name),'utf8'),context);};
context=vm.createContext(scope);
vm.runInContext(fs.readFileSync(path.join(directory,'inference-worker.js'),'utf8'),context);
const deadline=Date.now()+10000;
async function run(){
  while(!messages.some(m=>m.type==='ready')){if(Date.now()>deadline)throw new Error('Worker initialization timed out');await new Promise(r=>setTimeout(r,20));}
  scope.onmessage({data:{pixels:new Float32Array(10),id:1}});
  assert.equal(messages.at(-1).type,'error');
  scope.onmessage({data:{pixels:new Float32Array(19200).fill(128),id:2}});
  const result=messages.at(-1);assert.equal(result.type,'result');assert.equal(result.id,2);
  assert.deepEqual(Object.keys(result.scores).sort(),['bacteria','normal','virus']);
  assert.ok(Math.abs(Object.values(result.scores).reduce((a,b)=>a+b,0)-1)<.03);
  scope.onmessage({data:{pixels:new Float32Array(19200).fill(128),id:3}});
  assert.deepEqual(messages.at(-1).scores,result.scores);
  scope.onmessage({data:{pixels:new Float32Array(19200).fill(NaN),id:4}});
  assert.equal(messages.at(-1).type,'error');
  console.log('PASS: actual WASM initialization, invalid inputs, finite scores, repeat inference. Browser UI not covered.');
}
run().catch(error=>{console.error(error);process.exitCode=1;});
