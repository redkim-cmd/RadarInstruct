const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const localModule = path.join(__dirname,'../src/radarinstruct/data_construction/rqa/distance_review_web/selection.js');
const {summarizePoints,selectPolygonPoints} = require(localModule);

function data(ranges){const result=new Float32Array(ranges.length*6);ranges.forEach((r,i)=>{result[i*6]=1;result[i*6+1]=r;});return result;}

test('selected distance uses median and reports mean, spread and extremes',()=>{
  const result=summarizePoints(data([2,4,6,100]),new Set([0,1,2,3]));
  assert.deepEqual(result,{count:4,distance:5,iqr:26,min:2,max:100,mean:28});
});
test('single-point selection labels its actual distance',()=>{
  const result=summarizePoints(data([3.5]),new Set([0]));assert.equal(result.distance,3.5);assert.equal(result.iqr,0);assert.equal(result.count,1);
});
test('missing returns, invalid IDs, nonfinite and nonpositive distances cannot enter summaries',()=>{
  const points=data([0,NaN,Infinity,-3,7,8]);points[4*6]=0;
  const result=summarizePoints(points,new Set([-1,0,1,2,3,4,5,6,2.5]));assert.equal(result.count,1);assert.equal(result.distance,8);
  const empty=summarizePoints(points,new Set([0,1,2,3,4]));assert.equal(empty.distance,null);assert.equal(empty.count,0);assert.equal(empty.iqr,null);
});
test('rectangle polygon includes only valid raw-grid cell centers and respects distance filters',()=>{
  const points=data([1,2,3,4,5,6,7,8,9,10,11,12]);points[6*6]=0;
  const ids=selectPolygonPoints(points,[[1,0],[3,0],[3,3],[1,3]],4,3,3,11);
  assert.deepEqual([...ids],[2,5,9,10]);assert.equal(summarizePoints(points,ids).distance,8);
});
test('off-grid, reversed rectangle corners and empty selection are safe',()=>{
  const points=data([1,2,3,4]);
  const ids=selectPolygonPoints(points,[[4,4],[-1,4],[-1,-1],[4,-1]],2,2);assert.deepEqual([...ids],[0,1,2,3]);
  assert.equal(selectPolygonPoints(points,[[10,10],[20,10],[20,20],[10,20]],2,2).size,0);
});
