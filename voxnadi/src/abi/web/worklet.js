class CaptureProcessor extends AudioWorkletProcessor {
  constructor(){super();this.buffer=new Float32Array(4096);this.length=0;this.active=true;this.port.onmessage=e=>{if(e.data==='stop'){if(this.length)this.port.postMessage(this.buffer.slice(0,this.length));this.length=0;this.active=false;this.port.postMessage('stopped');}};}
  process(inputs){if(!this.active)return false;const channels=inputs[0];if(!channels?.length)return true;for(let i=0;i<channels[0].length;i++){let sample=0;for(const c of channels)sample+=c[i]/channels.length;this.buffer[this.length++]=sample;if(this.length===this.buffer.length){this.port.postMessage(this.buffer);this.buffer=new Float32Array(4096);this.length=0;}}return true;}
}
registerProcessor('capture-processor',CaptureProcessor);
