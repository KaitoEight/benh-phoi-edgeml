// JSON-lines runner for repeated baseline inference without restarting WASM.
delete global.fetch;
const readline = require('readline');
const Module = require('../wasm_library/edge-impulse-standalone.js');
Module.onRuntimeInitialized = () => {
  const input = readline.createInterface({ input: process.stdin });
  input.on('line', line => {
    let ptr = 0, result;
    try {
      const pixels = JSON.parse(line);
      if (!Array.isArray(pixels) || pixels.length !== 19200 || !pixels.every(Number.isFinite)) {
        throw new Error('Expected 19200 finite grayscale values');
      }
      const data = new Float32Array(pixels);
      ptr = Module._malloc(data.byteLength);
      Module.HEAPF32.set(data, ptr / 4);
      result = Module.run_classifier(ptr, data.length, false);
      if (result.result !== 0) throw new Error(`Classifier status ${result.result}`);
      const scores = {};
      for (let i = 0; i < result.size(); i++) {
        const entry = result.get(i);
        scores[entry.label] = entry.value;
        entry.delete();
      }
      process.stdout.write(JSON.stringify({ scores }) + '\n');
    } catch (error) {
      process.stdout.write(JSON.stringify({ error: error.message }) + '\n');
    } finally {
      if (result) result.delete();
      if (ptr) Module._free(ptr);
    }
  });
};
