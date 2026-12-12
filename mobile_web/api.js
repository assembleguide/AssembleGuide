// Track 2 transport. Server owns all live decisions; no local fallback.
(function(root){
'use strict';
const WIDTH=1080, HEIGHT=1920;
function crop(w,h){if(!(w>0&&h>0))throw Error('카메라 영상 크기 오류');const ratio=WIDTH/HEIGHT;const sw=Math.min(w,h*ratio),sh=Math.min(h,w/ratio);return {sx:(w-sw)/2,sy:(h-sh)/2,sw,sh};}
function urlFor(location,design){if(!/^D\d{2}$/.test(design))throw Error('공식 설계 ID가 아닙니다.');const key=new URLSearchParams(location.search||'').get('key');return `${location.protocol==='https:'?'wss:':'ws:'}//${location.host}/ws/frames?design=${encodeURIComponent(design)}&device=phone_live`+(key===null?'':'&key='+encodeURIComponent(key));}
class Stream {
 constructor({video,canvas,onMessage,onFailure,location=root.location,Socket=root.WebSocket,timeout=120000}){Object.assign(this,{video,canvas,onMessage,onFailure,location,Socket,timeout});canvas.width=WIDTH;canvas.height=HEIGHT;this.ready=false;this.sending=false;this.ending=false;this.closed=false;this.last=-1;this.sent=0;this.bufferLimit=512*1024;this.encoding=false;}
 connect(design){this.ws=new this.Socket(urlFor(this.location,design));this.watch('서버 모델 준비 시간이 초과되었습니다.',this.timeout);this.ws.onmessage=e=>{if(this.closed)return;let m;try{m=JSON.parse(e.data);}catch{return this.fail('서버 응답 JSON 오류');}if(!m||typeof m.type!=='string')return this.fail('서버 응답 형식 오류');if(m.type==='ready'){if(this.ending)return;this.ready=true;clearTimeout(this.deadline);}if(m.type==='frame'&&!this.ending&&this.sending)this.watch('서버 영상 응답이 지연됩니다. 세션을 다시 시작하세요.',30000);if(m.type==='error')return this.fail(m.message||'서버 오류');if(m.type==='done'){this.terminal=true;this.stopFrames();clearTimeout(this.deadline);}this.onMessage(m);};this.ws.onerror=()=>this.fail('AI 서버 연결 오류');this.ws.onclose=()=>{if(!this.closed&&!this.terminal)this.fail('AI 서버 연결이 끊겼습니다. 빈 판부터 다시 시작하세요.');};}
 watch(message,ms){clearTimeout(this.deadline);this.deadline=setTimeout(()=>this.fail(message),ms);}
 startFrames(){if(!this.ready||this.ending||this.closed||this.sending)return false;this.sending=true;this.watch('서버의 빈 판 등록 응답이 없습니다.',30000);this.tick();this.timer=setInterval(()=>this.tick(),100);return true;}
 tick(){const v=this.video,w=this.ws;if(!this.sending||this.closed||this.ending||!w||w.readyState!==1||this.encoding||w.bufferedAmount>this.bufferLimit||v.readyState<2||v.currentTime===this.last)return;try{const r=crop(v.videoWidth,v.videoHeight);this.last=v.currentTime;this.canvas.getContext('2d').drawImage(v,r.sx,r.sy,r.sw,r.sh,0,0,WIDTH,HEIGHT);this.encoding=true;this.canvas.toBlob(b=>{this.encoding=false;if(!this.sending||this.closed||this.ending||w.readyState!==1)return;if(!b)return this.fail('JPEG 인코딩 실패');try{w.send(b);this.sent++;}catch(e){this.fail(e.message);}},'image/jpeg',0.8);}catch(e){this.encoding=false;this.fail(e.message);}}
 control(type){if(!this.ready||this.closed||this.ending||this.ws?.readyState!==1||!['confirm','skip'].includes(type)||!this.sending)return false;try{this.ws.send(JSON.stringify({type}));return true;}catch(e){this.fail(e.message);return false;}}
 end(){if(this.closed||this.ending||this.terminal)return;this.ending=true;this.stopFrames();if(this.ws?.readyState!==1)return this.fail('서버에 종료 요청을 보낼 수 없습니다.');try{this.ws.send(JSON.stringify({type:'end'}));this.watch('서버 종료 응답이 없습니다. 결과 저장 여부를 확인하세요.',30000);}catch(e){this.fail(e.message);}}
 stopFrames(){this.sending=false;clearInterval(this.timer);}
 fail(message){if(this.closed||this.terminal)return;this.close();this.onFailure(message);}
 close(){this.closed=true;this.stopFrames();clearTimeout(this.deadline);if(this.ws&&this.ws.readyState<2)this.ws.close();}
}
root.AssemblyAPI={WIDTH,HEIGHT,crop,urlFor,Stream,mock(observation,expected,accepted){return root.TopVision.judgeObservation(observation,expected,accepted);}};
})(typeof window==='undefined'?globalThis:window);
