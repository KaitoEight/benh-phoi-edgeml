// Standalone WASM classifier runner for Node.js
delete global.fetch;
const path = require('path');
const Module = require(path.join(__dirname, 'edge-impulse-standalone.js'));

let isInitialized = false;
let inputPayload = null;

function tryRun() {
    if (!isInitialized || inputPayload === null) return;
    try {
        const pixels = JSON.parse(inputPayload);
        const rawData = new Float32Array(pixels);
        const numBytes = rawData.length * rawData.BYTES_PER_ELEMENT;
        const ptr = Module._malloc(numBytes);
        const heapBytes = new Uint8Array(Module.HEAPU8.buffer, ptr, numBytes);
        heapBytes.set(new Uint8Array(rawData.buffer));
        
        const startTime = Date.now();
        const ret = Module.run_classifier(heapBytes.byteOffset, rawData.length, false);
        const durationMs = Date.now() - startTime;
        
        let results = {};
        for (let i = 0; i < ret.size(); i++) {
            let cat = ret.get(i);
            results[cat.label] = Number(cat.value.toFixed(4));
            cat.delete();
        }
        ret.delete();
        Module._free(ptr);
        
        console.log(JSON.stringify({ success: true, results, durationMs }));
        process.exitCode = 0;
    } catch (err) {
        console.error(JSON.stringify({ success: false, error: err.message }));
        process.exitCode = 1;
    }
}

Module.onRuntimeInitialized = () => {
    isInitialized = true;
    tryRun();
};

let buffer = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { buffer += chunk; });
process.stdin.on('end', () => {
    inputPayload = buffer;
    tryRun();
});
