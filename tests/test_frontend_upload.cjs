const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const elements=new Map();
function elem(id){
 if(elements.has(id))return elements.get(id);
 let obj={id,value:'',textContent:'',innerHTML:'',hidden:false,checked:false,disabled:false,style:{},events:{},children:[],classList:{add(){},remove(){},toggle(){}},previousElementSibling:{},
 addEventListener(n,f){this.events[n]=f;},removeAttribute(n){delete this[n];},setAttribute(n,v){this[n]=v;},querySelectorAll(){return [];},appendChild(x){this.children.push(x);},focus(){},scrollIntoView(){}};
 elements.set(id,obj);return obj;
}
const document={getElementById:elem,querySelectorAll:()=>[],querySelector:s=>s==='.nav-toggle'?null:elem(s),createElement:n=>elem('created-'+n),addEventListener(){}};
const pending=[],response=data=>({ok:true,json:async()=>data});
const context={document,window:{scrollTo(){}},navigator:{},console,URL:{createObjectURL:f=>'blob:'+f.name,revokeObjectURL(){}},FormData:class{append(){}},fetch:async url=>{
 if(url==='/api/analyze')return new Promise(resolve=>pending.push(resolve));
 if(url==='/api/health')return response({model_loaded:true,crop_v3_loaded:true,weather_key_configured:true,vision_fallback_available:true,crops:['wheat','corn','tomato']});
 return response([]);
}};
vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../frontend/app.js'),'utf8'),context);
const choose=name=>elem('photo').events.change({target:{files:[{name,type:'image/jpeg'}]}}),submit=()=>elem('check-form').events.submit({preventDefault(){}});
const positive=crop=>({diagnosis:{rejected:false,guidance_blocked:true,disease_id:crop+'_healthy',top:[{disease_id:crop+'_healthy',confidence:.95}],quality_warnings:[],crop_candidates:[]},disease:{crop,crop_scientific:crop,name:'Healthy',pathogen:'none',is_healthy:true,symptoms:'none',favoured_by:'none'},weather:{source:'manual',days:[]}});
(async()=>{
 await new Promise(r=>setImmediate(r));choose('wheat.jpg');elem('crop-select').value='wheat';elem('vision-consent').checked=true;
 const old=submit();assert.equal(elem('submit').disabled,true);choose('maize.jpg');assert.equal(elem('submit').disabled,false);assert.equal(elem('crop-select').value,'');assert.equal(elem('vision-consent').checked,false);
 const next=submit();pending.shift()(response(positive('wheat')));await old;assert.equal(elem('results').hidden,true);assert.equal(elem('dx-crop').textContent,'');assert.equal(elem('submit').disabled,true);
 pending.shift()(response(positive('corn')));await next;assert.equal(elem('result-photo').src,'blob:maize.jpg');assert.equal(elem('dx-crop').textContent,'corn');
 choose('random.jpg');assert.equal(elem('dx-crop').textContent,'');const third=submit();pending.shift()(response({diagnosis:{rejected:true,crop_review:false,reason:'Not a supported crop'}}));await third;
 assert.equal(elem('diagnosis-details').hidden,true);assert.equal(elem('treat-block').hidden,true);assert.equal(elem('dx-crop').textContent,'');assert.equal(elem('verdict-title').textContent,'No supported crop detected');console.log('PASS stale upload and rejection race, consent and prior crop reset');
})().catch(e=>{console.error(e);process.exitCode=1});
