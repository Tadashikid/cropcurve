const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const elements=new Map();
function elem(id){
 if(elements.has(id))return elements.get(id);
 let obj={id,value:'',textContent:'',innerHTML:'',hidden:false,checked:false,disabled:false,style:{},events:{},children:[],classList:{add(){},remove(){},toggle(){}},previousElementSibling:{},
 addEventListener(n,f){this.events[n]=f;},removeAttribute(n){delete this[n];},setAttribute(n,v){this[n]=v;},querySelectorAll(){return [];},appendChild(x){this.children.push(x);},focus(){},scrollIntoView(){}};
 elements.set(id,obj);return obj;
}
let sequence=0;const document={getElementById:elem,querySelectorAll:()=>[],querySelector:s=>s==='.nav-toggle'?null:elem(s),createElement:n=>n==='canvas'?{width:0,height:0,getContext:()=>({fillRect(){},drawImage(){}}),toBlob:cb=>cb({size:850000,type:"image/jpeg"})}:elem('created-'+n+'-'+(++sequence)),addEventListener(){}};
const pending=[],uploads=[],submitted=[],response=data=>({ok:true,json:async()=>data});
const context={document,window:{scrollTo(){}},navigator:{},console,URL:{createObjectURL:f=>'blob:'+f.name,revokeObjectURL(){}},Image:class{set src(v){this.naturalWidth=3500;this.naturalHeight=2500;queueMicrotask(()=>this.onload());}},File:class{constructor(parts,name,options){this.size=parts[0].size;this.name=name;this.type=options.type;}},FormData:class{constructor(){this.entries={};}append(k,v){this.entries[k]=v;}},fetch:async (url,opts)=>{
 if(url==='/api/analyze'){uploads.push(opts.body.entries.image);submitted.push(opts.body.entries);return new Promise(resolve=>pending.push(resolve));}
 if(url==='/api/health')return response({model_loaded:true,crop_v5_loaded:true,crop_v3_loaded:true,crop_v7_foreground_loaded:true,crop_v10_available:true,weather_key_configured:true,vision_fallback_available:true,crops:['wheat','corn','tomato']});
 return response([]);
}};
elem('crop-select').options=[{textContent:''},{value:'__v2__'},{value:'__legacy__'}];
elem('crop-select').insertBefore=(option)=>elem('crop-select').options.splice(1,0,option);
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../frontend/app.js'),'utf8'),context);
const choose=(name,size=100000)=>elem('photo').events.change({target:{files:[{name,type:'image/jpeg',size}]}}),submit=()=>elem('check-form').events.submit({preventDefault(){}});
const positive=crop=>({diagnosis:{rejected:false,guidance_blocked:true,disease_id:crop+'_healthy',top:[{disease_id:crop+'_healthy',confidence:.95}],quality_warnings:[],crop_candidates:[]},disease:{crop,crop_scientific:crop,name:'Healthy',pathogen:'none',is_healthy:true,symptoms:'none',favoured_by:'none'},weather:{source:'manual',days:[]}});
(async()=>{
 await new Promise(r=>setImmediate(r));
 assert.equal(elem('crop-select').options[0].textContent,'Detect automatically (16 crops, V7)');
 assert.equal(elem('crop-select').options[1].value,'__v10__');
 elem('crop-select').value='__v10__';choose('comparison.jpg');
 assert.equal(elem('crop-select').value,'__v10__');const cmp=submit();
 assert.equal(submitted.at(-1).crop,'__v10__');pending.shift()(response(positive('wheat')));await cmp;
 elem('crop-select').value='';choose('wheat.jpg');elem('crop-select').value='wheat';elem('vision-consent').checked=true;
 const old=submit();assert.equal(elem('submit').disabled,true);choose('maize.jpg');assert.equal(elem('submit').disabled,false);assert.equal(elem('crop-select').value,'');assert.equal(elem('vision-consent').checked,false);
 const next=submit();pending.shift()(response(positive('wheat')));await old;assert.equal(elem('results').hidden,true);assert.equal(elem('dx-crop').textContent,'');assert.equal(elem('submit').disabled,true);
 pending.shift()(response(positive('corn')));await next;assert.equal(elem('result-photo').src,'blob:maize.jpg');assert.equal(elem('dx-crop').textContent,'corn');
 choose('random.jpg');assert.equal(elem('dx-crop').textContent,'');const third=submit();pending.shift()(response({diagnosis:{rejected:true,crop_review:false,reason:'Not a supported crop'}}));await third;
 assert.equal(elem('diagnosis-details').hidden,true);assert.equal(elem('treat-block').hidden,true);assert.equal(elem('dx-crop').textContent,'');assert.equal(elem('verdict-title').textContent,'No supported crop detected');assert.equal(uploads[0].size,100000);
 choose('huge.png',7000000);const large=submit();await new Promise(r=>setImmediate(r));assert.equal(uploads.at(-1).size,850000);assert.equal(uploads.at(-1).name,'huge.jpg');pending.shift()(response(positive('tomato')));await large;
 choose('stale-large.png',7000000);const stale=submit();choose('replacement.jpg');await stale;assert.equal(pending.length,0);
 choose('ambiguous.jpg');const ambiguous=submit();
 const original=positive('tomato'); original.diagnosis.crop_score=.27; original.diagnosis.low_confidence=true;
 const dx={...original.diagnosis,disease_id:'tomato_late_blight',top:[{disease_id:'tomato_late_blight',confidence:.21}]};
 const disease={...original.disease,id:'tomato_late_blight',name:'Late blight',is_healthy:false};
 const weather={source:'manual',days:[{date:'2026-12-29',temp:20,humidity:90,rain_mm:1},{date:'2026-12-30',temp:20,humidity:90,rain_mm:1}]};
 const sim={horizon_days:2,threshold:.1,no_action:[.02,.03,.05],treated:{},action:{status:'low_risk'}};
 pending.shift()(response({diagnosis:dx,disease,weather,recommendation:null,simulation:null,
   primary_preview:{diagnosis:dx,disease,provisional:true,simulation:sim,recommendation:{primary:null,notes:['Confirm first'],cultural_practices:'Monitor leaves'}}}));
 await ambiguous;assert.equal(elem('verdict-title').textContent,'If confirmed: No spray needed yet.');assert.equal(elem('curve-block').hidden,false);
 assert.equal(elem('treat-title').textContent,'Treatment options if confirmed');assert.equal(elem('treat-block').hidden,false);assert.ok(elem('readout').innerHTML.includes('If the crop and disease are confirmed'));
 choose('too-low.jpg');const below=submit();pending.shift()(response({...original,diagnosis:{...original.diagnosis,crop_score:.1},primary_preview:null}));await below;
 assert.equal(elem('verdict-title').textContent,'Diagnosis needs confirmation');assert.equal(elem('curve-block').hidden,true);
 assert.ok(!fs.readFileSync(path.join(__dirname,'../frontend/index.html'),'utf8').includes('candidate-plans-details'));
 console.log('PASS stale upload, rejection race, consent, prior crop reset, oversized upload compression, conditional primary chart and threshold; no dropdown');
})().catch(e=>{console.error(e);process.exitCode=1});
