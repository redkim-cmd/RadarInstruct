/* Geometry and summaries shared by drawing, filtering and distance display. */
(function(root){
  'use strict';
  function quantile(sorted,q){const i=(sorted.length-1)*q,a=Math.floor(i),f=i-a;return sorted[a]*(1-f)+sorted[Math.min(a+1,sorted.length-1)]*f;}
  function validPoint(data,id){return Number.isInteger(id)&&id>=0&&id*6+5<data.length&&data[id*6]>0&&Number.isFinite(data[id*6+1])&&data[id*6+1]>0;}
  function summarizePoints(data,ids){
    const ranges=data?[...ids].filter(id=>validPoint(data,id)).map(id=>data[id*6+1]).sort((a,b)=>a-b):[];
    if(!ranges.length)return {count:0,distance:null,iqr:null,min:null,max:null,mean:null};
    return {count:ranges.length,distance:quantile(ranges,.5),iqr:quantile(ranges,.75)-quantile(ranges,.25),min:ranges[0],max:ranges[ranges.length-1],mean:ranges.reduce((a,b)=>a+b,0)/ranges.length};
  }
  function pointInPolygon(x,y,poly){let inside=false;for(let i=0,j=poly.length-1;i<poly.length;j=i++){const a=poly[i],b=poly[j];if(((a[1]>y)!==(b[1]>y))&&(x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]))inside=!inside;}return inside;}
  function selectPolygonPoints(data,poly,width,height,min=0,max=Infinity){
    const ids=new Set();if(!data||poly.length<3)return ids;
    const minx=Math.max(0,Math.floor(Math.min(...poly.map(p=>p[0])))),maxx=Math.min(width-1,Math.ceil(Math.max(...poly.map(p=>p[0]))));
    const miny=Math.max(0,Math.floor(Math.min(...poly.map(p=>p[1])))),maxy=Math.min(height-1,Math.ceil(Math.max(...poly.map(p=>p[1]))));
    for(let y=miny;y<=maxy;y++)for(let x=minx;x<=maxx;x++){const id=y*width+x,r=data[id*6+1];if(validPoint(data,id)&&r>=min&&r<=max&&pointInPolygon(x+.5,y+.5,poly))ids.add(id);}
    return ids;
  }
  const api={summarizePoints,pointInPolygon,selectPolygonPoints};
  if(typeof module==='object'&&module.exports)module.exports=api;else root.ReviewSelection=api;
})(typeof window==='object'?window:globalThis);
