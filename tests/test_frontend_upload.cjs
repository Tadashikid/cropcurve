const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const elements=new Map();
function elem(id){
 if(elements.has(id))return elements.get(id);
 let obj={id,value:'',textContent:'',innerHTML:'',hidden:false,checked:false,disabled:false,style:{},events:{},children:[],classList:{add(){},remove(){},toggle(){}},previousElementSibling:{},
 addEventListener(n,f){this.events[n]=f;},removeAttribute(n){delete this[n];},setAttribute(n,v){this[n]=v;},querySelectorAll(){return [];},appendChild(x){this.children.push(x);},focus(){},scrollIntoView(){}};
 elements.set(id,obj);return obj;
}
const document={getElementById:elem,querySelectorAll:()=>[],querySelector:s=>s==='.nav-toggle'?null:elem(s),createElement:n=>n==='canvas'?{width:0,height:0,getContext:()=>({fillRect(){},drawImage(){}}),toBlob:cb=>cb({size:850000,type:"image/jpeg"})}:elem('created-'+n),addEventListener(){}};
const pending=[],uploads=[],response=data=>({ok:true,json:async()=>data});
const context={document,window:{scrollTo(){}},navigator:{},console,URL:{createObjectURL:f=>'blob:'+f.name,revokeObjectURL(){}},Image:class{set src(v){this.naturalWidth=3500;this.naturalHeight=2500;queueMicrotask(()=>this.onload());}},File:class{constructor(parts,name,options){this.size=parts[0].size;this.name=name;this.type=options.type;}},FormData:class{constructor(){this.entries={};}append(k,v){this.entries[k]=v;}},fetch:async (url,opts)=>{
 if(url==='/api/analyze'){uploads.push(opts.body.entries.image);return new Promise(resolve=>pending.push(resolve));}
 if(url==='/api/health')return response({model_loaded:true,crop_v5_loaded:true,crop_v3_loaded:true,weather_key_configured:true,vision_fallback_available:true,crops:['wheat','corn','tomato']});
 return response([]);
}};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../frontend/app.js'),'utf8'),context);
const choose=(name,size=100000)=>elem('photo').events.change({target:{files:[{name,type:'image/jpeg',size}]}}),submit=()=>elem('check-form').events.submit({preventDefault(){}});
const positive=crop=>({diagnosis:{rejected:false,guidance_blocked:true,disease_id:crop+'_healthy',top:[{disease_id:crop+'_healthy',confidence:.95}],quality_warnings:[],crop_candidates:[]},disease:{crop,crop_scientific:crop,name:'Healthy',pathogen:'none',is_healthy:true,symptoms:'none',favoured_by:'none'},weather:{source:'manual',days:[]}});
(async()=>{
 await new Promise(r=>setImmediate(r));choose('wheat.jpg');elem('crop-select').value='wheat';elem('vision-consent').checked=true;
 const old=submit();assert.equal(elem('submit').disabled,true);choose('maize.jpg');assert.equal(elem('submit').disabled,false);assert.equal(elem('crop-select').value,'');assert.equal(elem('vision-consent').checked,false);
 const next=submit();pending.shift()(response(positive('wheat')));await old;assert.equal(elem('results').hidden,true);assert.equal(elem('dx-crop').textContent,'');assert.equal(elem('submit').disabled,true);
 pending.shift()(response(positive('corn')));await next;assert.equal(elem('result-photo').src,'blob:maize.jpg');assert.equal(elem('dx-crop').textContent,'corn');
 choose('random.jpg');assert.equal(elem('dx-crop').textContent,'');const third=submit();pending.shift()(response({diagnosis:{rejected:true,crop_review:false,reason:'Not a supported crop'}}));await third;
 assert.equal(elem('diagnosis-details').hidden,true);assert.equal(elem('treat-block').hidden,true);assert.equal(elem('dx-crop').textContent,'');assert.equal(elem('verdict-title').textContent,'No supported crop detected');assert.equal(uploads[0].size,100000);
 choose('huge.png',7000000);const large=submit();await new Promise(r=>setImmediate(r));assert.equal(uploads.at(-1).size,850000);assert.equal(uploads.at(-1).name,'huge.jpg');pending.shift()(response(positive('tomato')));await large;
 choose('stale-large.png',7000000);const stale=submit();choose('replacement.jpg');await stale;assert.equal(pending.length,0);
 console.log('PASS stale upload and rejection race, consent, prior crop reset, and oversized upload compression');
})().catch(e=>{console.error(e);process.exitCode=1});
