function triClassify(a, b, c) {
  if (a <= 0) { return 0; } if (b <= 0) { return 0; } if (c <= 0) { return 0; }
  if (a + b <= c) { return 0; } if (a + c <= b) { return 0; } if (b + c <= a) { return 0; }
  if (a === b) { if (b === c) { return 3; } return 2; }
  if (a === c) { return 2; }
  if (b === c) { return 2; }
  return 1;
}
var IN = [[1,1,1],[3,4,5],[5,5,3],[0,1,1],[1,2,3],[7,7,7],[10,6,10],[3,3,5],[100,100,100],[1,1,2],[5,12,13],[-1,2,3]];
for (var k = 0; k < IN.length; k++) console.log(triClassify(IN[k][0], IN[k][1], IN[k][2]));
