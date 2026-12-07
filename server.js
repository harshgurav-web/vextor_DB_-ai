const express = require('express');
const fs = require('fs');
const path = require('path');

const DIMS = 16;
const app = express();
app.use(express.json({ limit: '10mb' }));

// ---------- distance metrics ----------
function euclidean(a,b){let s=0;for(let i=0;i<a.length;i++){const d=a[i]-b[i];s+=d*d;}return Math.sqrt(s);}
function cosine(a,b){let dot=0,na=0,nb=0;for(let i=0;i<a.length;i++){dot+=a[i]*b[i];na+=a[i]*a[i];nb+=b[i]*b[i];}if(na<1e-9||nb<1e-9)return 1;return 1-dot/(Math.sqrt(na)*Math.sqrt(nb));}
function manhattan(a,b){let s=0;for(let i=0;i<a.length;i++)s+=Math.abs(a[i]-b[i]);return s;}
function getDistFn(m){if(m==='cosine')return cosine;if(m==='manhattan')return manhattan;return euclidean;}

// ---------- BruteForce ----------
class BruteForce{
  constructor(){this.items=[];}
  insert(v){this.items.push(v);}
  knn(q,k,dist){const r=this.items.map(v=>[dist(q,v.emb),v.id]);r.sort((a,b)=>a[0]-b[0]);return r.slice(0,k);}
  remove(id){this.items=this.items.filter(v=>v.id!==id);}
}

// ---------- KDTree ----------
class KDNode{constructor(item){this.item=item;this.left=null;this.right=null;}}
class KDTree{
  constructor(dims){this.dims=dims;this.root=null;}
  _ins(n,v,d){
    if(!n)return new KDNode(v);
    const ax=d%this.dims;
    if(v.emb[ax]<n.item.emb[ax])n.left=this._ins(n.left,v,d+1);
    else n.right=this._ins(n.right,v,d+1);
    return n;
  }
  insert(v){this.root=this._ins(this.root,v,0);}
  _knn(n,q,k,d,dist,heap){
    if(!n)return;
    const dn=dist(q,n.item.emb);
    heap.push([dn,n.item.id]);
    heap.sort((a,b)=>b[0]-a[0]);
    if(heap.length>k)heap.pop();
    const ax=d%this.dims;
    const diff=q[ax]-n.item.emb[ax];
    const closer=diff<0?n.left:n.right;
    const farther=diff<0?n.right:n.left;
    this._knn(closer,q,k,d+1,dist,heap);
    const worst=heap.length<k?Infinity:heap[0][0];
    if(heap.length<k||Math.abs(diff)<worst)this._knn(farther,q,k,d+1,dist,heap);
  }
  knn(q,k,dist){
    const heap=[];
    this._knn(this.root,q,k,0,dist,heap);
    heap.sort((a,b)=>a[0]-b[0]);
    return heap;
  }
  rebuild(items){this.root=null;for(const v of items)this.insert(v);}
  _destroy(n){} // gc
}

// ---------- HNSW ----------
class HNSW{
  constructor(m=16,efBuild=200){this.M=m;this.M0=2*m;this.efBuild=efBuild;this.mL=1/Math.log(m);this.rngState=42;this.G=new Map();this.topLayer=-1;this.entryPt=-1;}
  _rand(){// simple deterministic-ish rng
    this.rngState=(this.rngState*1664525+1013904223)>>>0;
    return this.rngState/0x100000000;
  }
  randLevel(){return Math.floor(-Math.log(Math.max(this._rand(),1e-12))*this.mL);}
  searchLayer(q,ep,ef,lyr,dist){
    const vis=new Set();const cands=[];const found=[];
    const d0=dist(q,this.G.get(ep).item.emb);
    vis.add(ep);cands.push([d0,ep]);found.push([d0,ep]);
    // min-heap cands, max-heap found
    const popMin=arr=>{let mi=0;for(let i=1;i<arr.length;i++)if(arr[i][0]<arr[mi][0])mi=i;return arr.splice(mi,1)[0];};
    while(cands.length){
      const [cd,cid]=popMin(cands);
      const worstFound=found.length?found.reduce((a,b)=>a[0]>b[0]?a:b)[0]:Infinity;
      if(found.length>=ef&&cd>worstFound)break;
      const node=this.G.get(cid);
      if(lyr>=node.nbrs.length)continue;
      for(const nid of node.nbrs[lyr]){
        if(vis.has(nid)||!this.G.has(nid))continue;
        vis.add(nid);
        const nd=dist(q,this.G.get(nid).item.emb);
        const wf=found.length?found.reduce((a,b)=>a[0]>b[0]?a:b)[0]:Infinity;
        if(found.length<ef||nd<wf){
          cands.push([nd,nid]);found.push([nd,nid]);
          if(found.length>ef){
            let mi=0;for(let i=1;i<found.length;i++)if(found[i][0]>found[mi][0])mi=i;
            found.splice(mi,1);
          }
        }
      }
    }
    found.sort((a,b)=>a[0]-b[0]);
    return found;
  }
  selectNbrs(cands,maxM){return cands.slice(0,Math.min(cands.length,maxM)).map(c=>c[1]);}
  insert(item,dist){
    const id=item.id;const lvl=this.randLevel();
    this.G.set(id,{item,maxLyr:lvl,nbrs:Array.from({length:lvl+1},()=>[])});
    if(this.entryPt===-1){this.entryPt=id;this.topLayer=lvl;return;}
    let ep=this.entryPt;
    for(let lc=this.topLayer;lc>lvl;lc--){
      if(lc<this.G.get(ep).nbrs.length){
        const W=this.searchLayer(item.emb,ep,1,lc,dist);
        if(W.length)ep=W[0][1];
      }
    }
    for(let lc=Math.min(this.topLayer,lvl);lc>=0;lc--){
      const W=this.searchLayer(item.emb,ep,this.efBuild,lc,dist);
      const maxM=lc===0?this.M0:this.M;
      const sel=this.selectNbrs(W,maxM);
      this.G.get(id).nbrs[lc]=sel;
      for(const nid of sel){
        if(!this.G.has(nid))continue;
        const n=this.G.get(nid);
        if(n.nbrs.length<=lc)n.nbrs.length=lc+1;
        if(!n.nbrs[lc])n.nbrs[lc]=[];
        n.nbrs[lc].push(id);
        if(n.nbrs[lc].length>maxM){
          const ds=n.nbrs[lc].filter(c=>this.G.has(c)).map(c=>[dist(this.G.get(nid).item.emb,this.G.get(c).item.emb),c]);
          ds.sort((a,b)=>a[0]-b[0]);
          n.nbrs[lc]=ds.slice(0,maxM).map(d=>d[1]);
        }
      }
      if(W.length)ep=W[0][1];
    }
    if(lvl>this.topLayer){this.topLayer=lvl;this.entryPt=id;}
  }
  knn(q,k,ef,dist){
    if(this.entryPt===-1)return [];
    let ep=this.entryPt;
    for(let lc=this.topLayer;lc>0;lc--){
      if(lc<this.G.get(ep).nbrs.length){
        const W=this.searchLayer(q,ep,1,lc,dist);
        if(W.length)ep=W[0][1];
      }
    }
    const W=this.searchLayer(q,ep,Math.max(ef,k),0,dist);
    return W.slice(0,k);
  }
  remove(id){
    if(!this.G.has(id))return;
    for(const [nid,nd] of this.G){
      for(const layer of nd.nbrs){
        const idx=layer.indexOf(id); if(idx>=0)layer.splice(idx,1);
      }
    }
    if(this.entryPt===id){
      this.entryPt=-1;
      for(const [nid] of this.G){if(nid!==id){this.entryPt=nid;break;}}
    }
    this.G.delete(id);
  }
  getInfo(){
    const gi={topLayer:this.topLayer,nodeCount:this.G.size(),nodesPerLayer:[],edgesPerLayer:[],nodes:[],edges:[]};
    const maxL=Math.max(this.topLayer+1,1);
    gi.nodesPerLayer=Array(maxL).fill(0);
    gi.edgesPerLayer=Array(maxL).fill(0);
    for(const [id,nd] of this.G){
      gi.nodes.push({id,metadata:nd.item.metadata,category:nd.item.category,maxLyr:nd.maxLyr});
      for(let lc=0;lc<=nd.maxLyr&&lc<maxL;lc++){
        gi.nodesPerLayer[lc]++;
        if(lc<nd.nbrs.length){
          for(const nid of nd.nbrs[lc]){
            if(id<nid){
              gi.edgesPerLayer[lc]++;
              gi.edges.push({src:id,dst:nid,lyr:lc});
            }
          }
        }
      }
    }
    return gi;
  }
  size(){return this.G.size();}
}

// ---------- VectorDB ----------
class VectorDB{
  constructor(d){this.dims=d;this.store=new Map();this.bf=new BruteForce();this.kdt=new KDTree(d);this.hnsw=new HNSW(16,200);this.nextId=1;}
  insert(meta,cat,emb,dist){const v={id:this.nextId++,metadata:meta,category:cat,emb};this.store.set(v.id,v);this.bf.insert(v);this.kdt.insert(v);this.hnsw.insert(v,dist);return v.id;}
  remove(id){if(!this.store.has(id))return false;this.store.delete(id);this.bf.remove(id);this.hnsw.remove(id);const rem=[...this.store.values()];this.kdt.rebuild(rem);return true;}
  search(q,k,metric,algo){
    const dfn=getDistFn(metric);const t0=process.hrtime.bigint();
    let raw;
    if(algo==='bruteforce')raw=this.bf.knn(q,k,dfn);
    else if(algo==='kdtree')raw=this.kdt.knn(q,k,dfn);
    else raw=this.hnsw.knn(q,k,50,dfn);
    const us=Number(process.hrtime.bigint()-t0)/1000;
    const hits=raw.map(([d,id])=>{const v=this.store.get(id);return v?{id:v.id,metadata:v.metadata,category:v.category,embedding:v.emb,distance:d}:null;}).filter(Boolean);
    return {results:hits,latencyUs:Math.round(us),algo,metric};
  }
  benchmark(q,k,metric){
    const dfn=getDistFn(metric);
    const time=fn=>{const t=process.hrtime.bigint();fn();return Number(process.hrtime.bigint()-t)/1000;};
    return {bruteforceUs:Math.round(time(()=>this.bf.knn(q,k,dfn))),kdtreeUs:Math.round(time(()=>this.kdt.knn(q,k,dfn))),hnswUs:Math.round(time(()=>this.hnsw.knn(q,k,50,dfn))),itemCount:this.store.size()};
  }
  all(){return [...this.store.values()];}
  hnswInfo(){return this.hnsw.getInfo();}
  size(){return this.store.size;}
}

// ---------- DocumentDB ----------
class DocumentDB{
  constructor(){this.store=new Map();this.hnsw=new HNSW(16,200);this.bf=new BruteForce();this.nextId=1;this.dims=0;}
  insert(title,text,emb){
    if(this.dims===0)this.dims=emb.length;
    const item={id:this.nextId++,title,text,emb};
    this.store.set(item.id,item);
    const vi={id:item.id,metadata:title,category:'doc',emb};
    this.hnsw.insert(vi,cosine);this.bf.insert(vi);
    return item.id;
  }
  search(q,k,maxDist=0.7){
    if(!this.store.size)return [];
    const raw=this.store.size<10?this.bf.knn(q,k,cosine):this.hnsw.knn(q,k,50,cosine);
    const out=[];
    for(const [d,id] of raw){if(this.store.has(id)&&d<=maxDist)out.push([d,this.store.get(id)]);}
    return out;
  }
  remove(id){if(!this.store.has(id))return false;this.store.delete(id);this.hnsw.remove(id);this.bf.remove(id);return true;}
  all(){return [...this.store.values()];}
  size(){return this.store.size;}
  getDims(){return this.dims;}
}

// ---------- Ollama client ----------
const OLLAMA_HOST='127.0.0.1';const OLLAMA_PORT=11434;
class OllamaClient{
  constructor(){this.embedModel='nomic-embed-text';this.genModel='llama3.2';}
  async isAvailable(){
    try{const r=await fetch(`http://${OLLAMA_HOST}:${OLLAMA_PORT}/api/tags`);return r.ok;}catch{return false;}
  }
  esc(s){return s.replace(/\\/g,'\\\\').replace(/"/g,'\\"').replace(/\n/g,'\\n').replace(/\r/g,'\\r').replace(/\t/g,'\\t');}
  parseEmbedding(body){
    const p=body.indexOf('"embedding"');if(p<0)return [];
    const i=body.indexOf('[',p);if(i<0)return [];
    let depth=1,e=i+1;
    while(e<body.length&&depth>0){if(body[e]==='[')depth++;else if(body[e]===']')depth--;e++;}
    return body.slice(i+1,e-1).split(',').map(x=>parseFloat(x)).filter(x=>!isNaN(x));
  }
  async embed(text){
    try{
      const r=await fetch(`http://${OLLAMA_HOST}:${OLLAMA_PORT}/api/embeddings`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:this.embedModel,prompt:text})});
      if(!r.ok)return [];
      const body=await r.text();
      return this.parseEmbedding(body);
    }catch{return [];}
  }
  async generate(prompt){
    try{
      const r=await fetch(`http://${OLLAMA_HOST}:${OLLAMA_PORT}/api/generate`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:this.genModel,prompt,stream:false})});
      if(!r.ok)return 'ERROR: Ollama unavailable. Run: ollama serve';
      const body=await r.json();
      return body.response||'';
    }catch{return 'ERROR: Ollama unavailable. Run: ollama serve';}
  }
}

// ---------- chunker ----------
function chunkText(text,chunkWords=250,overlapWords=30){
  const words=text.split(/\s+/).filter(Boolean);
  if(!words.length)return [];
  if(words.length<=chunkWords)return [text];
  const chunks=[];const step=chunkWords-overlapWords;
  for(let i=0;i<words.length;i+=step){
    const end=Math.min(i+chunkWords,words.length);
    chunks.push(words.slice(i,end).join(' '));
    if(end===words.length)break;
  }
  return chunks;
}

// ---------- instances ----------
const db=new VectorDB(DIMS);
const docDB=new DocumentDB();
const ollama=new OllamaClient();

// load demo
function loadDemo(){
  const dist=getDistFn('cosine');
  const data=[
  ["Linked List: nodes connected by pointers","cs",[0.90,0.85,0.72,0.68,0.12,0.08,0.15,0.10,0.05,0.08,0.06,0.09,0.07,0.11,0.08,0.06]],
  ["Binary Search Tree: O(log n) search and insert","cs",[0.88,0.82,0.78,0.74,0.15,0.10,0.08,0.12,0.06,0.07,0.08,0.05,0.09,0.06,0.07,0.10]],
  ["Dynamic Programming: memoization overlapping subproblems","cs",[0.82,0.76,0.88,0.80,0.20,0.18,0.12,0.09,0.07,0.06,0.08,0.07,0.08,0.09,0.06,0.07]],
  ["Graph BFS and DFS: breadth and depth first traversal","cs",[0.85,0.80,0.75,0.82,0.18,0.14,0.10,0.08,0.06,0.09,0.07,0.06,0.10,0.08,0.09,0.07]],
  ["Hash Table: O(1) lookup with collision chaining","cs",[0.87,0.78,0.70,0.76,0.13,0.11,0.09,0.14,0.08,0.07,0.06,0.08,0.07,0.10,0.08,0.09]],
  ["Calculus: derivatives integrals and limits","math",[0.12,0.15,0.18,0.10,0.91,0.86,0.78,0.72,0.08,0.06,0.07,0.09,0.07,0.08,0.06,0.10]],
  ["Linear Algebra: matrices eigenvalues eigenvectors","math",[0.20,0.18,0.15,0.12,0.88,0.90,0.82,0.76,0.09,0.07,0.08,0.06,0.10,0.07,0.08,0.09]],
  ["Probability: distributions random variables Bayes theorem","math",[0.15,0.12,0.20,0.18,0.84,0.80,0.88,0.82,0.07,0.08,0.06,0.10,0.09,0.06,0.09,0.08]],
  ["Number Theory: primes modular arithmetic RSA cryptography","math",[0.22,0.16,0.14,0.20,0.80,0.85,0.76,0.90,0.08,0.09,0.07,0.06,0.08,0.10,0.07,0.06]],
  ["Combinatorics: permutations combinations generating functions","math",[0.18,0.20,0.16,0.14,0.86,0.78,0.84,0.80,0.06,0.07,0.09,0.08,0.06,0.09,0.10,0.07]],
  ["Neapolitan Pizza: wood-fired dough San Marzano tomatoes","food",[0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.90,0.86,0.78,0.72,0.08,0.06,0.09,0.07]],
  ["Sushi: vinegared rice raw fish and nori rolls","food",[0.06,0.08,0.07,0.09,0.09,0.06,0.08,0.07,0.86,0.90,0.82,0.76,0.07,0.09,0.06,0.08]],
  ["Ramen: noodle soup with chashu pork and soft-boiled eggs","food",[0.09,0.07,0.06,0.08,0.08,0.09,0.07,0.06,0.82,0.78,0.90,0.84,0.09,0.07,0.08,0.06]],
  ["Tacos: corn tortillas with carnitas salsa and cilantro","food",[0.07,0.09,0.08,0.06,0.06,0.07,0.09,0.08,0.78,0.82,0.86,0.90,0.06,0.08,0.07,0.09]],
  ["Croissant: laminated pastry with buttery flaky layers","food",[0.06,0.07,0.10,0.09,0.10,0.06,0.07,0.10,0.85,0.80,0.76,0.82,0.09,0.07,0.10,0.06]],
  ["Basketball: fast-paced shooting dribbling slam dunks","sports",[0.09,0.07,0.08,0.10,0.08,0.09,0.07,0.06,0.08,0.07,0.09,0.06,0.91,0.85,0.78,0.72]],
  ["Football: tackles touchdowns field goals and strategy","sports",[0.07,0.09,0.06,0.08,0.09,0.07,0.10,0.08,0.07,0.09,0.08,0.07,0.87,0.89,0.82,0.76]],
  ["Tennis: racket volleys groundstrokes and Wimbledon serves","sports",[0.08,0.06,0.09,0.07,0.07,0.08,0.06,0.09,0.09,0.06,0.07,0.08,0.83,0.80,0.88,0.82]],
  ["Chess: openings endgames tactics strategic board game","sports",[0.25,0.20,0.22,0.18,0.22,0.18,0.20,0.15,0.06,0.08,0.07,0.09,0.80,0.84,0.78,0.90]],
  ["Swimming: butterfly freestyle backstroke Olympic competition","sports",[0.06,0.08,0.07,0.09,0.08,0.06,0.09,0.07,0.10,0.08,0.06,0.07,0.85,0.82,0.86,0.80]],
  ];
  for(const [meta,cat,emb] of data)db.insert(meta,cat,emb,dist);
}
loadDemo();

// ---------- routes ----------
app.get('/items',(req,res)=>res.json(db.all().map(v=>({id:v.id,metadata:v.metadata,category:v.category,embedding:v.emb}))));
app.get('/search',(req,res)=>{
  const q=(req.query.v||'').split(',').map(x=>parseFloat(x));
  if(q.length!==DIMS||q.some(isNaN))return res.json({error:`need ${DIMS}D vector`});
  const k=parseInt(req.query.k)||5;
  const metric=req.query.metric||'cosine';
  const algo=req.query.algo||'hnsw';
  res.json(db.search(q,k,metric,algo));
});
app.post('/insert',(req,res)=>{
  const {metadata,category,embedding}=req.body||{};
  if(!metadata||!Array.isArray(embedding)||embedding.length!==DIMS)return res.json({error:'invalid body'});
  const id=db.insert(metadata,category,embedding,getDistFn('cosine'));
  res.json({id});
});
app.delete(/^\/delete\/(\d+)$/, (req,res)=>{
  const id=parseInt(req.params[0]);
  res.json({ok:db.remove(id)});
});
app.get('/benchmark',(req,res)=>{
  const q=(req.query.v||'').split(',').map(x=>parseFloat(x));
  if(q.length!==DIMS||q.some(isNaN))return res.json({error:`need ${DIMS}D vector`});
  const k=parseInt(req.query.k)||5;
  const metric=req.query.metric||'cosine';
  res.json(db.benchmark(q,k,metric));
});
app.get('/hnsw-info',(req,res)=>res.json(db.hnswInfo()));
app.get('/status',async (req,res)=>{
  const up=await ollama.isAvailable();
  res.json({ollamaAvailable:up,embedModel:ollama.embedModel,genModel:ollama.genModel,docCount:docDB.size(),docDims:docDB.getDims(),demoDims:DIMS,demoCount:db.size()});
});
app.get('/stats',(req,res)=>res.json({count:db.size(),dims:DIMS,algorithms:['bruteforce','kdtree','hnsw'],metrics:['euclidean','cosine','manhattan']}));

// doc routes
app.post('/doc/insert',async (req,res)=>{
  const {title,text}=req.body||{};
  if(!title||!text)return res.json({error:'need title and text'});
  const chunks=chunkText(text,250,30);
  const ids=[];
  for(let i=0;i<chunks.length;i++){
    const emb=await ollama.embed(chunks[i]);
    if(!emb.length)return res.json({error:'Ollama unavailable. Install from https://ollama.com then run: ollama pull nomic-embed-text && ollama pull llama3.2'});
    const chunkTitle=chunks.length>1?`${title} [${i+1}/${chunks.length}]`:title;
    ids.push(docDB.insert(chunkTitle,chunks[i],emb));
  }
  res.json({ids,chunks:chunks.length,dims:docDB.getDims()});
});
app.delete(/^\/doc\/delete\/(\d+)$/, (req,res)=>{
  const id=parseInt(req.params[0]);
  res.json({ok:docDB.remove(id)});
});
app.get('/doc/list',(req,res)=>{
  const docs=docDB.all().map(d=>{
    const preview=d.text.length>120?d.text.slice(0,120)+'…':d.text;
    return {id:d.id,title:d.title,preview,words:d.text.split(/\s+/).filter(Boolean).length};
  });
  res.json(docs);
});
app.post('/doc/search',async (req,res)=>{
  const {question,k}=req.body||{};
  if(!question)return res.json({error:'need question'});
  const qEmb=await ollama.embed(question);
  if(!qEmb.length)return res.json({error:'Ollama unavailable'});
  const hits=docDB.search(qEmb,k||3);
  res.json({contexts:hits.map(([d,doc])=>({id:doc.id,title:doc.title,distance:d}))});
});
app.post('/doc/ask',async (req,res)=>{
  const {question,k}=req.body||{};
  if(!question)return res.json({error:'need question'});
  const qEmb=await ollama.embed(question);
  if(!qEmb.length)return res.json({error:'Ollama unavailable'});
  const hits=docDB.search(qEmb,k||3);
  let ctx='';
  for(let i=0;i<hits.length;i++)ctx+=`[${i+1}] ${hits[i][1].title}:\n${hits[i][1].text}\n\n`;
  const prompt='You are a helpful assistant. Answer the user\'s question directly. Use the provided context if it contains relevant information. If it doesn\'t, just use your own general knowledge. IMPORTANT: Do NOT mention the \'context\', \'provided text\', or say things like \'the context doesn\'t mention\'. Just answer the question naturally.\n\nContext:\n'+ctx+'Question: '+question+'\n\nAnswer:';
  const answer=await ollama.generate(prompt);
  res.json({answer,model:ollama.genModel,contexts:hits.map(([d,doc])=>({id:doc.id,title:doc.title,text:doc.text,distance:d})),docCount:docDB.size()});
});

// serve index.html
app.get('/',(req,res)=>res.type('html').send(fs.readFileSync(path.join(__dirname,'index.html'),'utf8')));

// cors preflight
app.options('*', (req,res)=>{res.set('Access-Control-Allow-Origin','*');res.set('Access-Control-Allow-Methods','GET,POST,DELETE,OPTIONS');res.set('Access-Control-Allow-Headers','Content-Type');res.sendStatus(204);});
app.use((req,res,next)=>{res.set('Access-Control-Allow-Origin','*');next();});

const PORT=8080;
app.listen(PORT,()=>{console.log('=== VectorDB Engine (JS) ===');console.log('http://localhost:'+PORT);console.log(db.size()+' demo vectors | '+DIMS+' dims | HNSW+KD-Tree+BruteForce');});
// check ollama
ollama.isAvailable().then(up=>{console.log('Ollama: '+(up?'ONLINE':'OFFLINE (install from ollama.com)'));if(up)console.log('  embed model: '+ollama.embedModel+'  gen model: '+ollama.genModel);});
