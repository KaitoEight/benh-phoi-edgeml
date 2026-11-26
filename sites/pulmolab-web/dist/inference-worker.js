let ready = false;
self.Module = {onRuntimeInitialized(){ready=true;self.postMessage({type:'ready'});},onAbort(reason){self.postMessage({type:'error',error:'Không nạp được mô hình: '+String(reason)});}};
importScripts('edge-impulse-standalone.js');
self.onmessage = ({data}) => {
  let ptr=0, result;
  try {
    if(!ready) throw new Error('Mô hình chưa sẵn sàng.');
    const pixels = data.pixels;
    if(!(pixels instanceof Float32Array)||pixels.length!==19200||!pixels.every(v=>Number.isFinite(v)&&v>=0&&v<=255)) throw new Error('Dữ liệu ảnh không hợp lệ.');
    ptr=Module._malloc(pixels.byteLength); Module.HEAPF32.set(pixels,ptr/4);
    const start=performance.now(); result=Module.run_classifier(ptr,pixels.length,false); const latency=performance.now()-start;
    if(result.result!==0) throw new Error('Mô hình không thể xử lý ảnh.');
    const scores={};
    for(let i=0;i<result.size();i++){const entry=result.get(i);scores[entry.label]=entry.value;entry.delete();}
    if(!['bacteria','normal','virus'].every(k=>Number.isFinite(scores[k])&&scores[k]>=0&&scores[k]<=1)) throw new Error('Đầu ra mô hình không hợp lệ.');
    self.postMessage({type:'result',scores,latency,id:data.id});
  }catch(error){self.postMessage({type:'error',error:error.message,id:data.id});}
  finally{if(result)result.delete();if(ptr)Module._free(ptr);}
};
